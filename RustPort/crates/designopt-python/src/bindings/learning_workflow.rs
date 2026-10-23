//! Additive native learning lifecycle controls, independent snapshots, and scheduled top-down response requests.

use super::acquisition::{PyResponseLimits, selection_result};
use super::callback_surrogate::{BindingModel, ModelTemplate, model_to_python};
use super::core_evaluation::callback_array;
use super::learning::{evaluate, predicted_region, run_option, run_options_result, stop_reason};
use super::scalars::checked_extract;
use super::scheduled_selectors::PyScheduledSelector;
use super::{PyDesignBox, RealArray2, callback_failure};
use designopt_core::{DesignBox, Result};
use designopt_surrogate::{
    CandidateRequest, CandidateStrategy, ExplorationCandidateStrategy, ExplorationMode,
    IndividualLimitCadence, LearningBatchPolicy, LearningFitOperation, LearningFitPolicy,
    LearningFitStage, LearningPredictionWork, LearningSamplingEvidence, LearningSnapshotMode,
    LearningWorkflowCallbacks, LearningWorkflowInitialization, LearningWorkflowIteration,
    LearningWorkflowOptions, LearningWorkflowResult, LearningWorkflowSelection,
    LearningWorkflowSnapshot, LearningWorkflowStrategy, PredictedRegion, ScheduledTopDownStrategy,
    SurrogateModel,
};
use ndarray::{Array2, ArrayD, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{cell::RefCell, rc::Rc};

type State = Option<ArrayD<f64>>;
type Iteration = LearningWorkflowIteration<BindingModel, ArrayD<f64>, State>;

/// Parse nested lifecycle controls independently from strategy settings; every numeric and Boolean value uses strict helpers.
pub(super) fn workflow_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<LearningWorkflowOptions> {
    workflow_options_from(LearningWorkflowOptions::default(), dictionary)
}

/// Apply explicit nested controls to a native workflow profile while retaining every omitted scientific default.
pub(super) fn workflow_options_from(
    mut options: LearningWorkflowOptions,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<LearningWorkflowOptions> {
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "run" => {
                    for (key, value) in value.cast::<PyDict>()? {
                        let name: String = key.extract()?;
                        if !run_option(&mut options.run, &name, &value)? {
                            return Err(PyValueError::new_err(format!(
                                "unknown workflow run option: {name}"
                            )));
                        }
                    }
                }
                "fit_policy" => {
                    options.fit_policy = match value.extract::<String>()?.as_str() {
                        "fresh_fit" => LearningFitPolicy::FreshFit,
                        "append_update" => LearningFitPolicy::AppendUpdate,
                        _ => {
                            return Err(PyValueError::new_err(
                                "fit_policy must be fresh_fit or append_update",
                            ));
                        }
                    }
                }
                "batch_policy" => {
                    options.batch_policy = match value.extract::<String>()?.as_str() {
                        "configured_batch" => LearningBatchPolicy::ConfiguredBatch,
                        "all_proposals" => LearningBatchPolicy::AllProposals,
                        _ => {
                            return Err(PyValueError::new_err(
                                "batch_policy must be configured_batch or all_proposals",
                            ));
                        }
                    }
                }
                "retain_empty_rounds" => options.retain_empty_rounds = checked_extract(&value)?,
                "snapshot" => {
                    for (key, value) in value.cast::<PyDict>()? {
                        let name: String = key.extract()?;
                        match name.as_str() {
                            "mode" => {
                                options.snapshot.mode = match value.extract::<String>()?.as_str() {
                                    "metrics_only" => LearningSnapshotMode::MetricsOnly,
                                    "parameters" => LearningSnapshotMode::Parameters,
                                    "checkpoints" => LearningSnapshotMode::Checkpoints,
                                    "full_models" => LearningSnapshotMode::FullModels,
                                    _ => {
                                        return Err(PyValueError::new_err(
                                            "snapshot mode must be metrics_only, parameters, checkpoints, or full_models",
                                        ));
                                    }
                                }
                            }
                            "cadence" => options.snapshot.cadence = checked_extract(&value)?,
                            "retain_final" => {
                                options.snapshot.retain_final = checked_extract(&value)?
                            }
                            _ => {
                                return Err(PyValueError::new_err(format!(
                                    "unknown workflow snapshot option: {name}"
                                )));
                            }
                        }
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown learning workflow option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy the native effective lifecycle controls without inferring snapshot providers or missing work evidence.
pub(super) fn options_result<'py>(
    py: Python<'py>,
    options: &LearningWorkflowOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("run", run_options_result(py, &options.run)?)?;
    result.set_item(
        "fit_policy",
        match options.fit_policy {
            LearningFitPolicy::FreshFit => "fresh_fit",
            LearningFitPolicy::AppendUpdate => "append_update",
        },
    )?;
    result.set_item(
        "batch_policy",
        match options.batch_policy {
            LearningBatchPolicy::ConfiguredBatch => "configured_batch",
            LearningBatchPolicy::AllProposals => "all_proposals",
        },
    )?;
    result.set_item("retain_empty_rounds", options.retain_empty_rounds)?;
    let snapshot = PyDict::new(py);
    snapshot.set_item(
        "mode",
        match options.snapshot.mode {
            LearningSnapshotMode::MetricsOnly => "metrics_only",
            LearningSnapshotMode::Parameters => "parameters",
            LearningSnapshotMode::Checkpoints => "checkpoints",
            LearningSnapshotMode::FullModels => "full_models",
        },
    )?;
    snapshot.set_item("cadence", options.snapshot.cadence)?;
    snapshot.set_item("retain_final", options.snapshot.retain_final)?;
    result.set_item("snapshot", snapshot)?;
    Ok(result)
}

/// Return native standard or top-down lifecycle defaults, including complete nested run and snapshot controls.
#[pyfunction]
#[pyo3(signature=(profile="default"))]
fn learning_workflow_defaults<'py>(py: Python<'py>, profile: &str) -> PyResult<Bound<'py, PyDict>> {
    let options = match profile {
        "default" => LearningWorkflowOptions::default(),
        "top_down" => LearningWorkflowOptions::top_down(),
        _ => return Err(PyValueError::new_err("profile must be default or top_down")),
    };
    options_result(py, &options)
}

/// Own only callback references; native algorithms borrow their synchronous adapters during one workflow call.
#[derive(Default)]
struct Collaborators {
    initial_sampler: Option<Py<PyAny>>,
    fitter: Option<Py<PyAny>>,
    parameter_snapshotter: Option<Py<PyAny>>,
    model_snapshotter: Option<Py<PyAny>>,
    trace_sink: Option<Py<PyAny>>,
    acquisition_updater: Option<Py<PyAny>>,
}

/// Reject unknown collaborator names and noncallable entries before any native physical work.
fn collaborators(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<Collaborators> {
    let mut callbacks = Collaborators::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            let target = match name.as_str() {
                "initial_sampler" => &mut callbacks.initial_sampler,
                "fitter" => &mut callbacks.fitter,
                "parameter_snapshotter" => &mut callbacks.parameter_snapshotter,
                "model_snapshotter" => &mut callbacks.model_snapshotter,
                "trace_sink" => &mut callbacks.trace_sink,
                "acquisition_updater" => &mut callbacks.acquisition_updater,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown learning workflow callback: {name}"
                    )));
                }
            };
            if value.is_none() {
                continue;
            }
            if !value.is_callable() {
                return Err(PyTypeError::new_err(format!(
                    "{name} must be callable or None"
                )));
            }
            *target = Some(value.unbind());
        }
    }
    Ok(callbacks)
}

/// Require side-effect collaborators to acknowledge success with None; errors remain their original Python failures.
pub(super) fn require_none(value: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if !value.is_none() {
        return Err(PyTypeError::new_err(format!("{name} must return None")));
    }
    Ok(())
}

/// Preserve the first Python error from an optional collaborator while the native runner uses its typed error channel.
pub(super) fn callback_result<T>(
    errors: &RefCell<Option<PyErr>>,
    result: PyResult<T>,
) -> Result<T> {
    match result {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    }
}

/// Copy actual immutable-request prediction counts, independently of physical evaluation and fitting counts.
pub(super) fn prediction_work<'py>(
    py: Python<'py>,
    record: LearningPredictionWork,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("calls", record.calls)?;
    result.set_item("rows", record.rows)?;
    Ok(result)
}

/// Copy complete native request evidence; unavailable evidence is None rather than a synthesized empty report.
pub(super) fn workflow_selection<'py>(
    py: Python<'py>,
    record: &LearningWorkflowSelection,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("selection", selection_result(py, &record.selection)?)?;
    result.set_item(
        "is_in_requested_region",
        record
            .is_in_requested_region
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    let evidence = record
        .evidence
        .as_ref()
        .map(|evidence| {
            let result = PyDict::new(py);
            let (kind, details) = match evidence {
                LearningSamplingEvidence::TwoRay(value) => (
                    "two_ray",
                    super::surrogate_sampling::line_diagnostics(py, value)?,
                ),
                LearningSamplingEvidence::RegionalPool(value) => (
                    "regional_pool",
                    super::surrogate_sampling::pool_diagnostics(py, value)?,
                ),
                LearningSamplingEvidence::Optimal(value) => (
                    "optimal",
                    super::surrogate_optimal_sampling::diagnostics_result(py, value)?,
                ),
            };
            result.set_item("kind", kind)?;
            result.set_item("diagnostics", details)?;
            PyResult::Ok(result)
        })
        .transpose()?;
    result.set_item("evidence", evidence)?;
    Ok(result)
}

/// Copy one completed native requested round, including its pre-update snapshot and nullable selected scores.
fn iteration_result<'py>(
    py: Python<'py>,
    record: &Iteration,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Bound<'py, PyDict>> {
    iteration_with_state(py, record, errors, &|py, state| {
        Ok(state
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py).into_any().unbind())
            .unwrap_or_else(|| py.None()))
    })
}

/// Copy one native round using its strategy's explicit state serializer; preserve all snapshot and work evidence.
pub(super) fn iteration_with_state<'py, A>(
    py: Python<'py>,
    record: &LearningWorkflowIteration<BindingModel, ArrayD<f64>, A>,
    errors: Rc<RefCell<Option<PyErr>>>,
    state_result: &impl Fn(Python<'_>, &A) -> PyResult<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("iteration", record.iteration)?;
    let selections = PyList::empty(py);
    for selected in &record.selections {
        selections.append(workflow_selection(py, selected)?)?;
    }
    result.set_item("selections", selections)?;
    result.set_item("designs", record.designs.to_owned().into_pyarray(py))?;
    result.set_item("measures", record.measures.to_owned().into_pyarray(py))?;
    result.set_item("acquisition", &record.acquisition)?;
    result.set_item(
        "acquisition_state",
        state_result(py, &record.acquisition_state)?,
    )?;
    let snapshot = record
        .snapshot
        .as_ref()
        .map(|snapshot| {
            let result = PyDict::new(py);
            match snapshot {
                LearningWorkflowSnapshot::Parameters(parameters) => {
                    result.set_item("kind", "parameters")?;
                    result.set_item("parameters", parameters.to_owned().into_pyarray(py))?;
                    result.set_item("model", py.None())?;
                }
                LearningWorkflowSnapshot::Model(model) => {
                    result.set_item("kind", "model")?;
                    result.set_item("parameters", py.None())?;
                    result.set_item(
                        "model",
                        model_to_python(py, model.as_ref().clone(), errors.clone())?,
                    )?;
                }
            }
            PyResult::Ok(result)
        })
        .transpose()?;
    result.set_item("snapshot", snapshot)?;
    result.set_item(
        "training_samples_before_update",
        record
            .training_samples_before_update
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "training_measures_before_update",
        record
            .training_measures_before_update
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "prediction_work",
        prediction_work(py, record.prediction_work)?,
    )?;
    result.set_item("skipped_repeated_rows", record.skipped_repeated_rows)?;
    result.set_item("repeated_evaluation_rows", record.repeated_evaluation_rows)?;
    result.set_item("truncated_rows", record.truncated_rows)?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// Return native final model, observations, optional history/checkpoint, and independent scientific work counters.
fn workflow_result<'py>(
    py: Python<'py>,
    record: LearningWorkflowResult<BindingModel, ArrayD<f64>, State>,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Bound<'py, PyDict>> {
    workflow_with_state(py, record, errors, &|py, state| {
        Ok(state
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py).into_any().unbind())
            .unwrap_or_else(|| py.None()))
    })
}

/// Copy native learning results for a typed strategy state without changing model, history, or optional evidence contracts.
pub(super) fn workflow_with_state<'py, A>(
    py: Python<'py>,
    record: LearningWorkflowResult<BindingModel, ArrayD<f64>, A>,
    errors: Rc<RefCell<Option<PyErr>>>,
    state_result: &impl Fn(Python<'_>, &A) -> PyResult<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "model",
        record
            .model
            .map(|model| model_to_python(py, model, errors.clone()))
            .transpose()?,
    )?;
    result.set_item("design_samples", record.design_samples.into_pyarray(py))?;
    result.set_item("measures", record.measures.into_pyarray(py))?;
    result.set_item(
        "evaluation_ledger",
        record.evaluation_ledger.into_pyarray(py),
    )?;
    let history = record
        .history
        .map(|records| {
            let result = PyList::empty(py);
            for record in records {
                result.append(iteration_with_state(
                    py,
                    &record,
                    errors.clone(),
                    state_result,
                )?)?;
            }
            PyResult::Ok(result)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item(
        "final_checkpoint",
        record
            .final_checkpoint
            .map(|record| iteration_with_state(py, &record, errors.clone(), state_result))
            .transpose()?,
    )?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("evaluator_calls", record.evaluator_calls)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("completed_rounds", record.completed_rounds)?;
    result.set_item("proposal_rounds", record.proposal_rounds)?;
    result.set_item(
        "prediction_work",
        prediction_work(py, record.prediction_work)?,
    )?;
    result.set_item("initial_sampling_calls", record.initial_sampling_calls)?;
    result.set_item("initial_proposed_rows", record.initial_proposed_rows)?;
    result.set_item("stop_reason", stop_reason(record.stop_reason))?;
    result.set_item(
        "effective_options",
        options_result(py, &record.effective_options)?,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// Adapt the established uncertainty/distance strategies without claiming separate acquisition-state or regional diagnostic evidence.
pub(super) struct PlainStrategy {
    pub(super) inner: ExplorationCandidateStrategy,
}

impl LearningWorkflowStrategy for PlainStrategy {
    type RoundState = State;
    /// Existing strategies have no mutable acquisition state.
    fn snapshot_state(&self) -> State {
        None
    }
    /// Select one native candidate batch while the workflow runner owns joint novelty and scientific budgets.
    fn propose(
        &mut self,
        request: &CandidateRequest<'_>,
        _iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        Ok(vec![self.inner.select(request, rng)?.into()])
    }
}

pub(super) struct StrategySettings {
    pub(super) candidate_count: usize,
    pub(super) retain_candidates: bool,
    pub(super) region: Option<PredictedRegion>,
    pub(super) individual_limit_cadence: IndividualLimitCadence,
    pub(super) exploration_cadence: Option<usize>,
    pub(super) exploration_factor: f64,
    pub(super) acquisition_state: State,
}

/// Parse strategy-specific controls and reject controls that the selected native strategy cannot use.
pub(super) fn strategy_options(
    strategy: &str,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<StrategySettings> {
    let mut options = StrategySettings {
        candidate_count: 1000,
        retain_candidates: false,
        region: None,
        individual_limit_cadence: IndividualLimitCadence::Every(3),
        exploration_cadence: None,
        exploration_factor: 0.0,
        acquisition_state: None,
    };
    if !matches!(strategy, "uncertainty" | "distance" | "scheduled_top_down") {
        return Err(PyValueError::new_err(
            "strategy must be uncertainty, distance, or scheduled_top_down",
        ));
    }
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            if (name == "region" && strategy == "scheduled_top_down")
                || (matches!(
                    name.as_str(),
                    "individual_limit_cadence"
                        | "exploration_cadence"
                        | "exploration_factor"
                        | "acquisition_state"
                ) && strategy != "scheduled_top_down")
            {
                return Err(PyValueError::new_err(format!(
                    "workflow strategy option {name} does not apply to {strategy}"
                )));
            }
            match name.as_str() {
                "candidate_count" => options.candidate_count = checked_extract(&value)?,
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                "region" => {
                    options.region = if value.is_none() {
                        None
                    } else {
                        Some(predicted_region(value.cast::<PyDict>()?)?)
                    }
                }
                "individual_limit_cadence" => {
                    options.individual_limit_cadence = if let Ok(name) = value.extract::<String>() {
                        match name.as_str() {
                            "disabled" => IndividualLimitCadence::Disabled,
                            "combined_only" => IndividualLimitCadence::CombinedOnly,
                            _ => {
                                return Err(PyValueError::new_err(
                                    "individual_limit_cadence must be disabled, combined_only, or a positive integer",
                                ));
                            }
                        }
                    } else {
                        IndividualLimitCadence::Every(checked_extract(&value)?)
                    }
                }
                "exploration_cadence" => options.exploration_cadence = checked_extract(&value)?,
                "exploration_factor" => options.exploration_factor = checked_extract(&value)?,
                "acquisition_state" => {
                    options.acquisition_state = if value.is_none() {
                        None
                    } else {
                        Some(callback_array(&value)?)
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown workflow strategy option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Select exactly one native initialization route; reject ignored arrays or regions before physical work.
pub(super) fn initialization(
    mode: &str,
    model: &BindingModel,
    designs: Option<RealArray2>,
    measures: Option<RealArray2>,
    region: Option<&PyDesignBox>,
) -> PyResult<LearningWorkflowInitialization<BindingModel>> {
    match (mode, designs, measures, region) {
        ("sample", None, None, region) => Ok(LearningWorkflowInitialization::Sample {
            region: region.map(|region| region.inner.clone()),
        }),
        ("model", None, None, None) => Ok(LearningWorkflowInitialization::Model(model.clone())),
        ("designs", Some(designs), None, None) => {
            Ok(LearningWorkflowInitialization::Designs(designs.0))
        }
        ("observations", Some(samples), Some(measures), None) => {
            Ok(LearningWorkflowInitialization::Observations {
                samples: samples.0,
                measures: measures.0,
            })
        }
        _ => Err(PyValueError::new_err(
            "initialization requires sample with optional region, model without arrays, designs with initial_designs, or observations with initial_designs and initial_measures",
        )),
    }
}

/// Run native response learning with explicit initialization, fit/batch policies, pre-update snapshots, and optional trace callbacks.
/// New designs remain in bounds; historical observations may lie outside narrowed proposal bounds. Fitted-model initialization costs no initial work.
/// Custom snapshot providers must return independent state. Completed physical work and external callback side effects cannot roll back.
#[pyfunction]
#[pyo3(signature=(model, evaluate, bounds, *, initialization="sample", initial_designs=None, initial_measures=None, initial_region=None, strategy="uncertainty", limits=None, options=None, strategy_options=None, callbacks=None, limit_selector=None, exploration_selector=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep lifecycle initialization and independently typed native collaborators visible."
)]
fn train_learning_workflow<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    evaluate: Py<PyAny>,
    bounds: &PyDesignBox,
    initialization: &str,
    initial_designs: Option<RealArray2>,
    initial_measures: Option<RealArray2>,
    initial_region: Option<&PyDesignBox>,
    strategy: &str,
    limits: Option<&PyResponseLimits>,
    options: Option<&Bound<'py, PyDict>>,
    strategy_options: Option<&Bound<'py, PyDict>>,
    callbacks: Option<&Bound<'py, PyDict>>,
    limit_selector: Option<&PyScheduledSelector>,
    exploration_selector: Option<&PyScheduledSelector>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    if !evaluate.bind(py).is_callable() {
        return Err(PyTypeError::new_err("evaluate must be callable"));
    }
    let options = workflow_options(options)?;
    let settings = self::strategy_options(strategy, strategy_options)?;
    let callbacks = collaborators(callbacks)?;
    if callbacks.initial_sampler.is_some() && initialization != "sample" {
        return Err(PyValueError::new_err(
            "initial_sampler requires initialization=sample",
        ));
    }
    if callbacks.acquisition_updater.is_some() && strategy != "scheduled_top_down" {
        return Err(PyValueError::new_err(
            "acquisition_updater requires strategy=scheduled_top_down",
        ));
    }
    if limits.is_some() && strategy != "scheduled_top_down" {
        return Err(PyValueError::new_err(
            "limits require strategy=scheduled_top_down",
        ));
    }
    if strategy != "scheduled_top_down"
        && (limit_selector.is_some() || exploration_selector.is_some())
    {
        return Err(PyValueError::new_err(
            "limit_selector and exploration_selector require strategy=scheduled_top_down",
        ));
    }
    let initial = self::initialization(
        initialization,
        &model.inner,
        initial_designs,
        initial_measures,
        initial_region,
    )?;
    let errors = model.errors.clone();
    errors.borrow_mut().take();
    let mut limit_adapter = limit_selector.map(|selector| selector.adapter(errors.clone()));
    let mut exploration_adapter =
        exploration_selector.map(|selector| selector.adapter(errors.clone()));
    let mut updater = |state: &State, iteration: usize| -> Result<State> {
        callback_result(
            &errors,
            Python::attach(|py| {
                let callback = callbacks
                    .acquisition_updater
                    .as_ref()
                    .expect("the updater is installed only when supplied");
                let value = callback.call1(
                    py,
                    (
                        state
                            .as_ref()
                            .map(|value| value.to_owned().into_pyarray(py)),
                        iteration,
                    ),
                )?;
                if value.is_none(py) {
                    Ok(None)
                } else {
                    callback_array(value.bind(py)).map(Some)
                }
            }),
        )
    };
    let mut selected: Box<dyn LearningWorkflowStrategy<RoundState = State> + '_> =
        if strategy == "scheduled_top_down" {
            let limits = limits
                .ok_or_else(|| PyValueError::new_err("scheduled_top_down requires limits"))?;
            let mut scheduler =
                ScheduledTopDownStrategy::new(limits.inner.clone(), settings.acquisition_state);
            scheduler.individual_limit_cadence = settings.individual_limit_cadence;
            scheduler.exploration_cadence = settings.exploration_cadence;
            scheduler.exploration_factor = settings.exploration_factor;
            scheduler.candidate_count = settings.candidate_count;
            scheduler.retain_candidates = settings.retain_candidates;
            if callbacks.acquisition_updater.is_some() {
                scheduler.acquisition_updater = Some(&mut updater);
            }
            if let Some(selector) = limit_adapter.as_mut() {
                scheduler.limit_selector = Some(selector);
            }
            if let Some(selector) = exploration_adapter.as_mut() {
                scheduler.exploration_selector = Some(selector);
            }
            Box::new(scheduler)
        } else {
            Box::new(PlainStrategy {
                inner: ExplorationCandidateStrategy {
                    mode: if strategy == "distance" {
                        ExplorationMode::Distance
                    } else {
                        ExplorationMode::Uncertainty
                    },
                    region: settings.region,
                    candidate_count: settings.candidate_count,
                    retain_candidates: settings.retain_candidates,
                },
            })
        };
    let mut sampler =
        |region: &DesignBox, count: usize, _rng: &mut dyn RngCore| -> Result<Array2<f64>> {
            callback_result(
                &errors,
                Python::attach(|py| {
                    let callback = callbacks
                        .initial_sampler
                        .as_ref()
                        .expect("the sampler is installed only when supplied");
                    let region = ndarray::stack(
                        ndarray::Axis(0),
                        &[region.lower().view(), region.upper().view()],
                    )
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                    Ok(callback
                        .call1(py, (region.into_pyarray(py), count))?
                        .extract::<RealArray2>(py)?
                        .0)
                }),
            )
        };
    let mut fitter = |current: &mut BindingModel,
                      samples: ArrayView2<'_, f64>,
                      measures: ArrayView2<'_, f64>,
                      stage: LearningFitStage|
     -> Result<()> {
        let fitted = callback_result(
            &errors,
            Python::attach(|py| {
                let callback = callbacks
                    .fitter
                    .as_ref()
                    .expect("the fitter is installed only when supplied");
                let wrapped = model_to_python(py, current.clone(), errors.clone())?;
                let metadata = PyDict::new(py);
                metadata.set_item(
                    "operation",
                    match stage.operation {
                        LearningFitOperation::Initial => "initial",
                        LearningFitOperation::Replace => "replace",
                        LearningFitOperation::Append => "append",
                    },
                )?;
                metadata.set_item("iteration", stage.iteration)?;
                let value = callback.call1(
                    py,
                    (
                        wrapped.clone_ref(py),
                        samples.to_owned().into_pyarray(py),
                        measures.to_owned().into_pyarray(py),
                        metadata,
                    ),
                )?;
                require_none(value.bind(py), "fitter")?;
                let fitted = wrapped.extract::<ModelTemplate>(py)?;
                if fitted.inner.training_data().is_none() {
                    return Err(PyValueError::new_err("fitter must leave a fitted model"));
                }
                Ok(fitted.inner)
            }),
        )?;
        *current = fitted;
        Ok(())
    };
    let mut parameters = |current: &BindingModel| -> Result<ArrayD<f64>> {
        callback_result(
            &errors,
            Python::attach(|py| {
                let callback = callbacks
                    .parameter_snapshotter
                    .as_ref()
                    .expect("the provider is installed only when supplied");
                let value =
                    callback.call1(py, (model_to_python(py, current.clone(), errors.clone())?,))?;
                callback_array(value.bind(py))
            }),
        )
    };
    let mut snapshot = |current: &BindingModel| -> Result<BindingModel> {
        callback_result(
            &errors,
            Python::attach(|py| {
                let callback = callbacks
                    .model_snapshotter
                    .as_ref()
                    .expect("the provider is installed only when supplied");
                let value =
                    callback.call1(py, (model_to_python(py, current.clone(), errors.clone())?,))?;
                let snapshot = value.extract::<ModelTemplate>(py)?;
                if snapshot.inner.training_data().is_none() {
                    return Err(PyValueError::new_err(
                        "model_snapshotter must return an independently fitted model checkpoint",
                    ));
                }
                Ok(snapshot.inner)
            }),
        )
    };
    let mut trace = |record: &Iteration| -> Result<()> {
        callback_result(
            &errors,
            Python::attach(|py| {
                let callback = callbacks
                    .trace_sink
                    .as_ref()
                    .expect("the trace is installed only when supplied");
                let value = callback.call1(py, (iteration_result(py, record, errors.clone())?,))?;
                require_none(value.bind(py), "trace_sink")
            }),
        )
    };
    let mut collaborators = LearningWorkflowCallbacks::default();
    if callbacks.initial_sampler.is_some() {
        collaborators.initial_sampler = Some(&mut sampler);
    }
    if callbacks.fitter.is_some() {
        collaborators.fitter = Some(&mut fitter);
    }
    if callbacks.parameter_snapshotter.is_some() {
        collaborators.parameter_snapshotter = Some(&mut parameters);
    }
    if callbacks.model_snapshotter.is_some() {
        collaborators.model_snapshotter = Some(&mut snapshot);
    }
    if callbacks.trace_sink.is_some() {
        collaborators.trace_sink = Some(&mut trace);
    }
    let evaluator = |samples: ArrayView2<'_, f64>| self::evaluate(&evaluate, &errors, samples);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = designopt_surrogate::train_learning_workflow(
        || Ok(model.inner.clone()),
        evaluator,
        &bounds.inner,
        initial,
        selected.as_mut(),
        &options,
        &mut collaborators,
        &mut rng,
    );
    workflow_result(py, model.finish(result)?, errors.clone())
}

/// Register the complete additive native lifecycle runner and discoverable native option profiles.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(learning_workflow_defaults, module)?)?;
    module.add_function(wrap_pyfunction!(train_learning_workflow, module)?)?;
    Ok(())
}
