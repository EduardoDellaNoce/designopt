//! Mapping learning workflow: learn selected responses while keeping every physical channel and the metadata.

use super::acquisition::PyResponseLimits;
use super::bayesian_learning::{require_callable, with_workflow_callbacks, workflow_callbacks};
use super::callback_surrogate::{BindingModel, ModelTemplate};
use super::learning_workflow::{
    PlainStrategy, callback_result, iteration_with_state, preset_selector, require_none,
    strategy_options, training_weight_limits, training_weights, workflow_with_state,
};
use super::mapping::PyMappingResponse;
use super::scalars::checked_extract;
use super::scheduled_selectors::PyScheduledSelector;
use super::{PyDesignBox, RealArray2, native_error};
use designopt_core::Result;
use designopt_surrogate::{
    ExplorationCandidateStrategy, ExplorationMode, LearningEvaluation, LearningResponseChoice,
    LearningWorkflowStrategy, MappingLearningCallbacks, MappingLearningEvaluationRecord,
    MappingLearningEvent, MappingLearningInitialization, MappingLearningResult, ResponseLimits,
    ScheduledTopDownStrategy, TrainingWeightFitter,
};
use ndarray::{Array1, ArrayD, ArrayView2};
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

type Metadata = Py<PyAny>;
type State = ();

/// Reborrow each supplied callback for one mapping call, so the trace of the call borrows only that local
/// scope.
///
/// A reborrow keeps an absent callback absent, and does not move the longer-lived callback container into the
/// lifetime of the trace.
fn scoped_callbacks<'short, 'long: 'short>(
    callbacks: &'short mut designopt_surrogate::LearningWorkflowCallbacks<
        'long,
        BindingModel,
        ArrayD<f64>,
        State,
    >,
) -> designopt_surrogate::LearningWorkflowCallbacks<'short, BindingModel, ArrayD<f64>, State> {
    designopt_surrogate::LearningWorkflowCallbacks {
        initial_sampler: callbacks
            .initial_sampler
            .as_mut()
            .map(|value| &mut **value as &mut dyn designopt_surrogate::BoxSamplingFunction),
        fitter: callbacks.fitter.as_mut().map(|value| {
            &mut **value as &mut dyn designopt_surrogate::LearningModelFitter<BindingModel>
        }),
        parameter_snapshotter: callbacks
            .parameter_snapshotter
            .as_mut()
            .map(|value| &mut **value as &mut dyn FnMut(&BindingModel) -> Result<ArrayD<f64>>),
        model_snapshotter: callbacks
            .model_snapshotter
            .as_mut()
            .map(|value| &mut **value as &mut dyn FnMut(&BindingModel) -> Result<BindingModel>),
        trace_sink: callbacks.trace_sink.as_mut().map(|value| {
            &mut **value
                as &mut dyn FnMut(
                    &designopt_surrogate::LearningWorkflowIteration<
                        BindingModel,
                        ArrayD<f64>,
                        State,
                    >,
                ) -> Result<()>
        }),
    }
}

/// Remove `training_weight_function` from a copy of the `callbacks` dictionary and return it, or None.
///
/// The copy then holds only the shared lifecycle callbacks. A value that is not callable raises `TypeError`.
fn take_training_weights(callbacks: &Bound<'_, PyDict>) -> PyResult<Option<Py<PyAny>>> {
    let Some(function) = callbacks.get_item("training_weight_function")? else {
        return Ok(None);
    };
    callbacks.del_item("training_weight_function")?;
    if function.is_none() {
        return Ok(None);
    }
    require_callable(&function, "training_weight_function")?;
    Ok(Some(function.unbind()))
}

/// One batch of physical evaluations: optional performance and physical feasibility rows and opaque metadata.
///
/// An unavailable channel (None) differs from a present channel with zero columns.
#[pyclass(name = "LearningEvaluation", frozen, module = "designoptrs")]
pub(super) struct PyLearningEvaluation {
    pub(super) inner: LearningEvaluation<Metadata>,
}

impl PyLearningEvaluation {
    /// Copy the numerical channels and share the same metadata object.
    pub(super) fn copied(&self, py: Python<'_>) -> LearningEvaluation<Metadata> {
        LearningEvaluation {
            performance: self.inner.performance.clone(),
            physical_feasibility: self.inner.physical_feasibility.clone(),
            metadata: self
                .inner
                .metadata
                .as_ref()
                .map(|value| value.clone_ref(py)),
        }
    }
}

#[pymethods]
impl PyLearningEvaluation {
    /// Copy the optional row-aligned channels; NaN raises `ValueError`, and signed infinity is valid.
    ///
    /// `metadata` is any Python object; it is kept by identity, not copied.
    #[new]
    #[pyo3(signature=(performance=None, physical_feasibility=None, metadata=None))]
    fn new(
        performance: Option<RealArray2>,
        physical_feasibility: Option<RealArray2>,
        metadata: Option<Metadata>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: LearningEvaluation::new(
                performance.map(|value| value.0),
                physical_feasibility.map(|value| value.0),
                metadata,
            )
            .map_err(native_error)?,
        })
    }

    /// Copy both channels of a `MappingResponse` and keep `metadata` by identity.
    ///
    /// Zero-column channels are copied as present channels.
    #[staticmethod]
    #[pyo3(signature=(response, metadata=None))]
    fn from_response(response: &PyMappingResponse, metadata: Option<Metadata>) -> Self {
        Self {
            inner: LearningEvaluation::from_core(&response.inner, metadata),
        }
    }

    /// Support the type hint `LearningEvaluation[Metadata]`; every parameter gives the same class.
    #[classmethod]
    fn __class_getitem__(
        class: &Bound<'_, PyType>,
        _metadata_type: &Bound<'_, PyAny>,
    ) -> Py<PyAny> {
        class.clone().into_any().unbind()
    }

    /// Return a copy of the performance rows, or None when unavailable.
    #[getter]
    fn performance<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .performance
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py))
    }

    /// Return a copy of the physical feasibility rows, or None when unavailable.
    #[getter]
    fn physical_feasibility<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .physical_feasibility
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py))
    }

    /// Return the opaque metadata object by identity, or None when absent.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> Option<Metadata> {
        self.inner
            .metadata
            .as_ref()
            .map(|value| value.clone_ref(py))
    }
}

/// Copy a native evaluation to a new `LearningEvaluation` that shares the metadata object.
pub(super) fn evaluation_result(
    py: Python<'_>,
    record: &LearningEvaluation<Metadata>,
) -> PyResult<Py<PyLearningEvaluation>> {
    Py::new(
        py,
        PyLearningEvaluation {
            inner: LearningEvaluation {
                performance: record.performance.clone(),
                physical_feasibility: record.physical_feasibility.clone(),
                metadata: record.metadata.as_ref().map(|value| value.clone_ref(py)),
            },
        },
    )
}

/// Call `evaluate(designs)` with a copy of the rows and require a `LearningEvaluation`.
pub(super) fn evaluate(
    callback: &Py<PyAny>,
    errors: &RefCell<Option<PyErr>>,
    rows: ArrayView2<'_, f64>,
) -> Result<LearningEvaluation<Metadata>> {
    callback_result(
        errors,
        Python::attach(|py| {
            let value = callback.call1(py, (rows.to_owned().into_pyarray(py),))?;
            Ok(value
                .extract::<PyRef<'_, PyLearningEvaluation>>(py)?
                .copied(py))
        }),
    )
}

/// Parse the `response` channel: "performance" or "physical-feasibility".
pub(super) fn response_choice(value: &str) -> PyResult<LearningResponseChoice> {
    match designopt_core::choice!(value, ["performance", "physical-feasibility"]) {
        Some("performance") => Ok(LearningResponseChoice::Performance),
        Some("physical-feasibility") => Ok(LearningResponseChoice::PhysicalFeasibility),
        _ => Err(PyValueError::new_err(
            "response must be performance or physical_feasibility",
        )),
    }
}

/// Select the initialization route; "observations" takes `initial_designs` and `initial_evaluation`.
///
/// The historical designs can lie outside the bounds. An array or region that the route does not use
/// raises `ValueError`.
pub(super) fn initialization<M>(
    mode: &str,
    model: M,
    designs: Option<RealArray2>,
    evaluation: Option<&PyLearningEvaluation>,
    region: Option<&PyDesignBox>,
) -> PyResult<MappingLearningInitialization<M, Metadata>> {
    match (mode, designs, evaluation, region) {
        ("sample", None, None, region) => Ok(MappingLearningInitialization::Sample {
            region: region.map(|value| value.inner.clone()),
        }),
        ("model", None, None, None) => Ok(MappingLearningInitialization::Model(model)),
        ("designs", Some(rows), None, None) => Ok(MappingLearningInitialization::Designs(rows.0)),
        ("observations", Some(samples), Some(evaluation), None) => {
            Ok(MappingLearningInitialization::Observations {
                samples: samples.0,
                evaluation: Python::attach(|py| evaluation.copied(py)),
            })
        }
        _ => Err(PyValueError::new_err(
            "initialization requires sample with optional region, model without arrays, designs with initial_designs, or observations with initial_designs and initial_evaluation",
        )),
    }
}

/// Convert the strategy state, which this workflow does not expose, to None.
fn state_result(py: Python<'_>, _state: &State) -> PyResult<Py<PyAny>> {
    Ok(py.None())
}

/// Copy the evaluation of one round, or None for a round without an evaluation.
pub(super) fn evaluation_record<'py>(
    py: Python<'py>,
    record: &MappingLearningEvaluationRecord<Metadata>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("iteration", record.iteration)?;
    result.set_item(
        "evaluation",
        record
            .evaluation
            .as_ref()
            .map(|value| evaluation_result(py, value))
            .transpose()?,
    )?;
    Ok(result)
}

/// Copy the mapping result.
///
/// The result holds the selected-response learning result, the combined evaluations, and the optional
/// evaluation history of each round.
pub(super) fn mapping_result<'py, M, A>(
    py: Python<'py>,
    record: MappingLearningResult<M, ArrayD<f64>, A, Metadata>,
    learning: impl FnOnce(
        designopt_surrogate::LearningWorkflowResult<M, ArrayD<f64>, A>,
    ) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "predicate",
        record.predicate.as_ref().map(|value| {
            super::classifier_learning::PyClassificationPredicate {
                inner: value.clone(),
            }
        }),
    )?;
    result.set_item("learning", learning(record.learning)?)?;
    result.set_item(
        "initial_evaluation",
        record
            .initial_evaluation
            .as_ref()
            .map(|value| evaluation_result(py, value))
            .transpose()?,
    )?;
    result.set_item(
        "performance",
        record.performance.map(|value| value.into_pyarray(py)),
    )?;
    result.set_item(
        "physical_feasibility",
        record
            .physical_feasibility
            .map(|value| value.into_pyarray(py)),
    )?;
    result.set_item(
        "evaluation_history",
        record
            .evaluation_history
            .map(|records| {
                let result = PyList::empty(py);
                for record in records {
                    result.append(evaluation_record(py, &record)?)?;
                }
                PyResult::Ok(result)
            })
            .transpose()?,
    )?;
    result.set_item(
        "final_checkpoint_evaluation",
        record
            .final_checkpoint_evaluation
            .as_ref()
            .map(|value| evaluation_record(py, value))
            .transpose()?,
    )?;
    Ok(result)
}

/// Learn a surrogate of selected responses, and keep every evaluated channel and its metadata.
///
/// `evaluate(designs)` returns a `LearningEvaluation`. The model learns the `response` channel
/// ("performance" or "physical-feasibility"), or the rows that `selector(evaluation)` returns; with a
/// `selector`, leave `response` at its default. The channels can hold signed infinity, and the model filters
/// the rejected rows. The other parameters are those of `train_learning_workflow`; "observations" uses
/// `initial_evaluation` (a `LearningEvaluation`) instead of `initial_measures`. `trace(record)` receives
/// `{round, evaluation}` for each round and returns None.
///
/// The result copies the numerical arrays and shares the metadata objects. A channel that a historical
/// evaluation lacks stays None in the combined evaluations.
#[pyfunction]
#[pyo3(signature=(model, evaluate, bounds, *, response="performance", selector=None, initialization="sample", initial_designs=None, initial_evaluation=None, initial_region=None, strategy="uncertainty", limits=None, options=None, strategy_options=None, callbacks=None, limit_selector=None, exploration_selector=None, trace=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep physical channels, response selection, lifecycle controls, and collaborators explicit."
)]
fn train_mapping_workflow<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    evaluate: Py<PyAny>,
    bounds: &PyDesignBox,
    response: &str,
    selector: Option<Py<PyAny>>,
    initialization: &str,
    initial_designs: Option<RealArray2>,
    initial_evaluation: Option<&PyLearningEvaluation>,
    initial_region: Option<&PyDesignBox>,
    strategy: &str,
    limits: Option<&PyResponseLimits>,
    options: Option<&Bound<'py, PyDict>>,
    strategy_options: Option<&Bound<'py, PyDict>>,
    callbacks: Option<&Bound<'py, PyDict>>,
    limit_selector: Option<&PyScheduledSelector>,
    exploration_selector: Option<&PyScheduledSelector>,
    trace: Option<Py<PyAny>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let response = designopt_core::choice!(response, ["performance"]).unwrap_or(response);
    require_callable(evaluate.bind(py), "evaluate")?;
    for (name, callback) in [("selector", &selector), ("trace", &trace)] {
        if let Some(callback) = callback {
            require_callable(callback.bind(py), name)?;
        }
    }
    let mut choice = response_choice(response)?;
    if selector.is_some() && response != "performance" {
        return Err(PyValueError::new_err(
            "selector owns response selection; omit response when supplying selector",
        ));
    }
    let options = super::learning_workflow::workflow_options_from(
        if strategy == "scheduled_top_down" {
            designopt_surrogate::LearningWorkflowOptions::top_down()
        } else {
            designopt_surrogate::LearningWorkflowOptions::default()
        },
        options,
    )?;
    let settings = self::strategy_options(strategy, strategy_options)?;
    // The weight function is removed from a copy, so the dictionary of the call does not change.
    let shared = callbacks.map(|dictionary| dictionary.copy()).transpose()?;
    let weight_function = shared
        .as_ref()
        .map(take_training_weights)
        .transpose()?
        .flatten();
    let callbacks = workflow_callbacks(shared.as_ref())?;
    if initialization != "sample" && callbacks.initial_sampler.is_some() {
        return Err(PyValueError::new_err(
            "initial_sampler requires initialization=sample",
        ));
    }
    if strategy != "scheduled_top_down" && limits.is_some() {
        return Err(PyValueError::new_err("limits require scheduled_top_down"));
    }
    if strategy != "scheduled_top_down"
        && (limit_selector.is_some() || exploration_selector.is_some())
    {
        return Err(PyValueError::new_err(
            "limit_selector and exploration_selector require strategy=scheduled_top_down",
        ));
    }
    // Training weights need the response limits of the run and own the fitter slot.
    let weight_limits = training_weight_limits(
        weight_function.is_some(),
        callbacks.fitter.is_some(),
        limits,
    )?;
    let initial = self::initialization(
        initialization,
        model.inner.clone(),
        initial_designs,
        initial_evaluation,
        initial_region,
    )?;
    let errors = model.errors.clone();
    errors.borrow_mut().take();
    let mut weights =
        |measures: ArrayView2<'_, f64>, limits: &ResponseLimits| -> Result<Array1<f64>> {
            let callback = weight_function
                .as_ref()
                .expect("the weight function is installed only when supplied");
            callback_result(&errors, training_weights(callback, measures, limits))
        };
    let mut weighted_fitter =
        weight_limits.map(|limits| TrainingWeightFitter::new(limits, &mut weights));
    let mut limit_adapter = limit_selector.map(|selector| selector.adapter(errors.clone()));
    let mut exploration_adapter =
        exploration_selector.map(|selector| selector.adapter(errors.clone()));
    // A top-down model type installs its preset selector on each slot without a supplied selector.
    let mut limit_preset = preset_selector(&settings, limit_adapter.is_some());
    let mut exploration_preset = preset_selector(&settings, exploration_adapter.is_some());
    let mut selected: Box<dyn LearningWorkflowStrategy<RoundState = State> + '_> =
        if strategy == "scheduled_top_down" {
            let limits = limits
                .ok_or_else(|| PyValueError::new_err("scheduled_top_down requires limits"))?;
            let mut scheduler = ScheduledTopDownStrategy::new(limits.inner.clone());
            scheduler.candidate_count = settings.candidate_count;
            scheduler.retain_candidates = settings.retain_candidates;
            scheduler.individual_limit_cadence = settings.individual_limit_cadence;
            scheduler.exploration_cadence = settings.exploration_cadence;
            scheduler.exploration_factor = settings.exploration_factor;
            if let Some(selector) = limit_adapter.as_mut() {
                scheduler.limit_selector = Some(selector);
            } else if let Some(selector) = limit_preset.as_mut() {
                scheduler.limit_selector = Some(selector);
            }
            if let Some(selector) = exploration_adapter.as_mut() {
                scheduler.exploration_selector = Some(selector);
            } else if let Some(selector) = exploration_preset.as_mut() {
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
                    candidate_count: settings.candidate_count.unwrap_or(1000),
                    retain_candidates: settings.retain_candidates,
                    region: settings.region,
                },
            })
        };
    let mut enriched_trace =
        |event: &MappingLearningEvent<'_, BindingModel, ArrayD<f64>, State, Metadata>| {
            callback_result(
                &errors,
                Python::attach(|py| {
                    let record = PyDict::new(py);
                    record.set_item(
                        "round",
                        iteration_with_state(py, event.round, errors.clone(), &state_result)?,
                    )?;
                    record.set_item(
                        "evaluation",
                        event
                            .evaluation
                            .map(|value| evaluation_result(py, value))
                            .transpose()?,
                    )?;
                    let value = trace
                        .as_ref()
                        .expect("installed enriched trace")
                        .call1(py, (record,))?;
                    require_none(value.bind(py), "trace")
                }),
            )
        };
    let mut selector_callback = |record: &LearningEvaluation<Metadata>| {
        callback_result(
            &errors,
            Python::attach(|py| {
                let result = selector
                    .as_ref()
                    .expect("installed selector")
                    .call1(py, (evaluation_result(py, record)?,))?;
                Ok(result.extract::<RealArray2>(py)?.0)
            }),
        )
    };
    let selected_responses: &mut dyn designopt_surrogate::LearningMeasureSelector<Metadata> =
        if selector.is_some() {
            &mut selector_callback
        } else {
            &mut choice
        };
    let evaluator = |rows: ArrayView2<'_, f64>| self::evaluate(&evaluate, &errors, rows);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let record = with_workflow_callbacks(
        &callbacks,
        &options.snapshot,
        errors.clone(),
        &state_result,
        |callbacks| {
            let mut learning = scoped_callbacks(callbacks);
            if let Some(weighted) = weighted_fitter.as_mut() {
                learning.fitter = Some(weighted);
            }
            let callbacks = MappingLearningCallbacks {
                learning,
                trace_sink: if trace.is_some() {
                    Some(&mut enriched_trace)
                } else {
                    None
                },
            };
            designopt_surrogate::train_mapping_workflow(
                || Ok(model.inner.clone()),
                evaluator,
                &bounds.inner,
                initial,
                selected.as_mut(),
                &options,
                callbacks,
                selected_responses,
                &mut rng,
            )
        },
    )?;
    mapping_result(py, record, |record| {
        workflow_with_state(py, record, errors.clone(), &state_result)
    })
}

/// Register the `LearningEvaluation` class and the mapping learning workflow.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLearningEvaluation>()?;
    module.add_function(wrap_pyfunction!(train_mapping_workflow, module)?)?;
    Ok(())
}
