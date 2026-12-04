//! Classifier learning workflow: labels from response limits, `WorkflowClassifier`, and
//! `ClassificationPredicate`.

use super::acquisition::PyResponseLimits;
use super::bayesian_learning::{require_callable, sample, sample_box, workflow_callbacks};
use super::classifier::{NativeClassifier, PyClassifier};
use super::core_evaluation::callback_array;
use super::learning::stop_reason;
use super::learning_workflow::{
    callback_result, options_result, prediction_work, require_none, workflow_options,
    workflow_selection,
};
use super::mapping_learning::{
    PyLearningEvaluation, evaluate, evaluation_result, initialization, mapping_result,
    response_choice,
};
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{BooleanArray1, PyDesignBox, RealArray1, RealArray2, native_error};
use designopt_core::{DesignBox, Result};
use designopt_surrogate::{
    ClassificationPredicate, ClassifierBoundaryDiagnostics, ClassifierBoundaryOptions,
    ClassifierBoundaryStrategy, ClassifierModel, ClassifierWorkflowModel, LearningFitOperation,
    LearningFitStage, LearningResponseChoice, LearningSnapshotMode, LearningWorkflowCallbacks,
    LearningWorkflowIteration, LearningWorkflowResult, LearningWorkflowSnapshot,
    MappingLearningCallbacks, MappingLearningEvent, PredictionModel, SurrogateModel,
    TrainableModel,
};
use ndarray::{ArrayD, ArrayView2};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{cell::RefCell, rc::Rc};

type Model = ClassifierWorkflowModel<NativeClassifier>;
type Iteration = LearningWorkflowIteration<Model, ArrayD<f64>, ClassifierBoundaryDiagnostics>;

/// The rule that turns evaluations into classifier labels: a response channel and its inclusive limits.
#[pyclass(name = "ClassificationPredicate", frozen, module = "designoptrs")]
pub(super) struct PyClassificationPredicate {
    pub(super) inner: ClassificationPredicate,
}

#[pymethods]
impl PyClassificationPredicate {
    /// Create the rule from `response` ("performance" or "physical-feasibility") and `ResponseLimits`.
    #[new]
    fn new(response: &str, limits: &PyResponseLimits) -> PyResult<Self> {
        Ok(Self {
            inner: ClassificationPredicate::new(
                response_choice(response)?,
                limits.inner.lower.clone(),
                limits.inner.upper.clone(),
            )
            .map_err(native_error)?,
        })
    }

    /// Return whether both predicates give the same labels, after scalar limits are broadcast.
    fn matches(&self, other: &Self) -> bool {
        self.inner.matches(&other.inner)
    }

    /// Return the canonical response channel name.
    #[getter]
    fn response(&self) -> &'static str {
        match self.inner.response {
            LearningResponseChoice::Performance => "performance",
            LearningResponseChoice::PhysicalFeasibility => "physical-feasibility",
        }
    }

    /// Return a copy of the normalized limits.
    #[getter]
    fn limits(&self) -> PyResponseLimits {
        PyResponseLimits {
            inner: self.inner.limits.clone(),
        }
    }
}

/// Copy the classifier with its label data.
fn copied_model(model: &Model) -> Result<Model> {
    model.snapshot_with(&mut |classifier| Ok(classifier.clone()))
}

/// A classifier for `train_classifier_workflow`, with its Boolean labels stored as 0/1 targets.
#[pyclass(name = "WorkflowClassifier", unsendable, module = "designoptrs")]
struct PyWorkflowClassifier {
    inner: Model,
}

#[pymethods]
impl PyWorkflowClassifier {
    /// Wrap a copy of an unfitted `Classifier` configuration.
    #[new]
    fn new(classifier: &PyClassifier) -> Self {
        Self {
            inner: Model::new(classifier.inner.clone()),
        }
    }

    /// Wrap a fitted classifier with its finite training designs and Boolean labels, without fitting again.
    ///
    /// The designs can lie outside later proposal bounds. The binding does not check that the labels match
    /// the fit.
    #[staticmethod]
    fn from_fitted(
        classifier: &PyClassifier,
        samples: RealArray2,
        labels: BooleanArray1,
        predicate: &PyClassificationPredicate,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Model::from_fitted(
                classifier.inner.clone(),
                samples.as_array(),
                labels.0.view(),
                predicate.inner.clone(),
            )
            .map_err(native_error)?,
        })
    }

    /// Fit 0/1 targets in a one-column array; the targets become Boolean labels.
    #[pyo3(signature=(samples, measures, *, weights=None))]
    fn fit(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        weights: Option<RealArray1>,
    ) -> PyResult<()> {
        self.inner
            .fit_weighted(
                samples.as_array(),
                measures.as_array(),
                weights.as_ref().map(|value| value.as_array()),
            )
            .map_err(native_error)
    }

    /// Append rows with 0/1 targets and fit the classifier again on all rows.
    #[pyo3(signature=(samples, measures, *, combined_weights=None))]
    fn update(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        combined_weights: Option<RealArray1>,
    ) -> PyResult<()> {
        match combined_weights {
            Some(weights) => self.inner.update_weighted(
                samples.as_array(),
                measures.as_array(),
                weights.as_array(),
            ),
            None => self.inner.update(samples.as_array(), measures.as_array()),
        }
        .map_err(native_error)
    }

    /// Return the signed decisions as a one-column `Prediction` without standard deviation.
    fn predict(&self, samples: RealArray2) -> PyResult<PyPrediction> {
        Ok(PyPrediction {
            inner: self
                .inner
                .predict(samples.as_array())
                .map_err(native_error)?,
        })
    }

    /// Classify finite rows, as `Classifier.classify` does.
    fn classify<'py>(&self, py: Python<'py>, samples: RealArray2) -> PyResult<Bound<'py, PyDict>> {
        let prediction = self
            .inner
            .classify(samples.as_array())
            .map_err(native_error)?;
        let result = PyDict::new(py);
        result.set_item("labels", prediction.labels.into_pyarray(py))?;
        result.set_item("decision", prediction.decision.into_pyarray(py))?;
        result.set_item(
            "probability_true",
            prediction
                .probability_true
                .map(|value| value.into_pyarray(py)),
        )?;
        Ok(result)
    }

    /// Return a copy of the wrapped `Classifier`, with its fit diagnostics.
    #[getter]
    fn classifier(&self) -> PyClassifier {
        PyClassifier {
            inner: self.inner.classifier().clone(),
        }
    }

    /// Return a copy of the Boolean training labels, or None before a successful fit.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<bool>>> {
        self.inner.labels().map(|value| value.into_pyarray(py))
    }

    /// Return the `ClassificationPredicate` that made the labels, or None before a workflow supplies it.
    #[getter]
    fn predicate(&self) -> Option<PyClassificationPredicate> {
        self.inner
            .predicate()
            .map(|value| PyClassificationPredicate {
                inner: value.clone(),
            })
    }

    /// Return a copy of the training data with 0/1 targets, as `CallbackSurrogate.training_data` does.
    #[getter]
    fn training_data<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .training_data()
            .map(|data| {
                let result = PyDict::new(py);
                result.set_item("samples", data.samples.to_owned().into_pyarray(py))?;
                result.set_item("measures", data.measures.to_owned().into_pyarray(py))?;
                result.set_item(
                    "sample_weights",
                    data.sample_weights
                        .as_ref()
                        .map(|value| value.to_owned().into_pyarray(py)),
                )?;
                result.set_item("accepted_rows", &data.accepted_rows)?;
                result.set_item("discarded_rows", data.discarded_rows)?;
                Ok(result)
            })
            .transpose()
    }
}

/// The model argument of `train_classifier_workflow`: a `Classifier` or a `WorkflowClassifier`.
struct ClassifierTemplate {
    inner: Model,
}

impl<'a, 'py> FromPyObject<'a, 'py> for ClassifierTemplate {
    type Error = PyErr;
    /// Copy a `Classifier` configuration or a `WorkflowClassifier` with its labels.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(model) = value.extract::<PyRef<'_, PyWorkflowClassifier>>() {
            return Ok(Self {
                inner: copied_model(&model.inner).map_err(native_error)?,
            });
        }
        if let Ok(model) = value.extract::<PyRef<'_, PyClassifier>>() {
            return Ok(Self {
                inner: Model::new(model.inner.clone()),
            });
        }
        Err(PyTypeError::new_err(
            "model must be Classifier or WorkflowClassifier",
        ))
    }
}

/// Copy the pool and prediction counts and the optional signed margins of one round.
///
/// The margins are not calibrated error probabilities.
fn boundary_result<'py>(
    py: Python<'py>,
    record: &ClassifierBoundaryDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("candidate_pools", record.candidate_pools)?;
    result.set_item("proposed_rows", record.proposed_rows)?;
    result.set_item("novel_rows", record.novel_rows)?;
    result.set_item("skipped_known_rows", record.skipped_known_rows)?;
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("used_retry", record.used_retry)?;
    result.set_item(
        "proposal_decisions",
        record
            .proposal_decisions
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "proposals",
        record
            .proposals
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "candidates",
        record
            .candidates
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "signed_decisions",
        record
            .signed_decisions
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    Ok(result)
}

/// Copy one classifier round, with its label targets and pre-update snapshots.
fn iteration_result<'py>(py: Python<'py>, record: &Iteration) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("iteration", record.iteration)?;
    let selections = PyList::empty(py);
    for record in &record.selections {
        selections.append(workflow_selection(py, record)?)?;
    }
    result.set_item("selections", selections)?;
    result.set_item("designs", record.designs.to_owned().into_pyarray(py))?;
    result.set_item("measures", record.measures.to_owned().into_pyarray(py))?;
    result.set_item("acquisition", &record.acquisition)?;
    result.set_item(
        "strategy_diagnostics",
        boundary_result(py, &record.strategy_diagnostics)?,
    )?;
    result.set_item(
        "snapshot",
        record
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
                            Py::new(
                                py,
                                PyWorkflowClassifier {
                                    inner: copied_model(model).map_err(native_error)?,
                                },
                            )?,
                        )?;
                    }
                }
                PyResult::Ok(result)
            })
            .transpose()?,
    )?;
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

/// Copy the workflow result with the final `WorkflowClassifier`; an unavailable physical channel stays None.
fn learning_result<'py>(
    py: Python<'py>,
    record: LearningWorkflowResult<Model, ArrayD<f64>, ClassifierBoundaryDiagnostics>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "model",
        record
            .model
            .map(|inner| Py::new(py, PyWorkflowClassifier { inner }))
            .transpose()?,
    )?;
    result.set_item("design_samples", record.design_samples.into_pyarray(py))?;
    result.set_item("measures", record.measures.into_pyarray(py))?;
    result.set_item(
        "evaluation_ledger",
        record.evaluation_ledger.into_pyarray(py),
    )?;
    result.set_item(
        "history",
        record
            .history
            .map(|records| {
                let result = PyList::empty(py);
                for record in records {
                    result.append(iteration_result(py, &record)?)?;
                }
                PyResult::Ok(result)
            })
            .transpose()?,
    )?;
    result.set_item(
        "final_checkpoint",
        record
            .final_checkpoint
            .as_ref()
            .map(|record| iteration_result(py, record))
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

/// Parse the `strategy_options` of `train_classifier_workflow`; an unknown key raises `ValueError`.
fn boundary_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ClassifierBoundaryOptions> {
    let mut options = ClassifierBoundaryOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "candidate_count" => options.candidate_count = checked_extract(&value)?,
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown classifier boundary option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Learn a classifier of the response limits in rounds near its decision boundary.
///
/// `evaluate(designs)` returns a `LearningEvaluation`. The `response` channel ("performance" or
/// "physical-feasibility") of each evaluation, compared with the inclusive `limits`, gives the label; signed
/// infinity is a valid response. `model` is a `Classifier` or a `WorkflowClassifier`. `initialization`,
/// `initial_designs`, `initial_region`, `options`, `callbacks`, and `seed` are those of
/// `train_learning_workflow`; "observations" uses `initial_evaluation` (a `LearningEvaluation`) instead of
/// `initial_measures`, and `callbacks` has no `training_weight_function`.
///
/// `strategy_options`: `candidate_count` (default 1000) and `retain_candidates` (default True). When the
/// pool holds no novel design, one retry draws ten times as many candidates. `sampler(region, count)`
/// replaces the pool sampler, and `trace(record)` receives each round. The decisions are signed margins,
/// not calibrated error probabilities.
#[pyfunction]
#[pyo3(signature=(model, evaluate, bounds, limits, *, response="performance", initialization="sample", initial_designs=None, initial_evaluation=None, initial_region=None, options=None, strategy_options=None, callbacks=None, sampler=None, trace=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep physical labels, initialization, lifecycle hooks, and pool controls visible."
)]
fn train_classifier_workflow<'py>(
    py: Python<'py>,
    model: ClassifierTemplate,
    evaluate: Py<PyAny>,
    bounds: &PyDesignBox,
    limits: &PyResponseLimits,
    response: &str,
    initialization: &str,
    initial_designs: Option<RealArray2>,
    initial_evaluation: Option<&PyLearningEvaluation>,
    initial_region: Option<&PyDesignBox>,
    options: Option<&Bound<'py, PyDict>>,
    strategy_options: Option<&Bound<'py, PyDict>>,
    callbacks: Option<&Bound<'py, PyDict>>,
    sampler: Option<Py<PyAny>>,
    trace: Option<Py<PyAny>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let initialization =
        designopt_core::choice!(initialization, ["sample"]).unwrap_or(initialization);
    require_callable(evaluate.bind(py), "evaluate")?;
    for (name, callback) in [("sampler", &sampler), ("trace", &trace)] {
        if let Some(callback) = callback {
            require_callable(callback.bind(py), name)?;
        }
    }
    let choice = response_choice(response)?;
    let options = workflow_options(options)?;
    let settings = boundary_options(strategy_options)?;
    let callbacks = workflow_callbacks(callbacks)?;
    if initialization != "sample" && callbacks.initial_sampler.is_some() {
        return Err(PyValueError::new_err(
            "initial_sampler requires initialization=sample",
        ));
    }
    let initial = self::initialization(
        initialization,
        copied_model(&model.inner).map_err(native_error)?,
        initial_designs,
        initial_evaluation,
        initial_region,
    )?;
    let errors = Rc::new(RefCell::new(None));
    let mut initial_sampler = |region: &DesignBox, count: usize, _rng: &mut dyn RngCore| {
        callback_result(
            &errors,
            sample(
                callbacks
                    .initial_sampler
                    .as_ref()
                    .expect("installed initial sampler"),
                region,
                count,
            ),
        )
    };
    let mut pool_sampler = |region: &DesignBox, count: usize, _rng: &mut dyn RngCore| {
        callback_result(
            &errors,
            sample_box(
                sampler.as_ref().expect("installed proposal sampler"),
                region,
                count,
            ),
        )
    };
    let mut fitter = |current: &mut Model,
                      rows: ArrayView2<'_, f64>,
                      labels: ArrayView2<'_, f64>,
                      stage: LearningFitStage| {
        let fitted = callback_result(
            &errors,
            Python::attach(|py| {
                let wrapped = Py::new(
                    py,
                    PyWorkflowClassifier {
                        inner: copied_model(current).map_err(native_error)?,
                    },
                )?;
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
                let value = callbacks.fitter.as_ref().expect("installed fitter").call1(
                    py,
                    (
                        wrapped.clone_ref(py),
                        rows.to_owned().into_pyarray(py),
                        labels.to_owned().into_pyarray(py),
                        metadata,
                    ),
                )?;
                require_none(value.bind(py), "fitter")?;
                let wrapped = wrapped.borrow(py);
                if wrapped.inner.training_data().is_none() {
                    return Err(PyValueError::new_err(
                        "fitter must leave a fitted WorkflowClassifier",
                    ));
                }
                copied_model(&wrapped.inner).map_err(native_error)
            }),
        )?;
        *current = fitted;
        Ok(())
    };
    let mut parameters = |current: &Model| {
        callback_result(
            &errors,
            Python::attach(|py| {
                let value = callbacks
                    .parameter_snapshotter
                    .as_ref()
                    .expect("installed parameter provider")
                    .call1(
                        py,
                        (Py::new(
                            py,
                            PyWorkflowClassifier {
                                inner: copied_model(current).map_err(native_error)?,
                            },
                        )?,),
                    )?;
                callback_array(value.bind(py))
            }),
        )
    };
    let mut snapshot = |current: &Model| {
        if callbacks.model_snapshotter.is_none() {
            return copied_model(current);
        }
        callback_result(
            &errors,
            Python::attach(|py| {
                let value = callbacks
                    .model_snapshotter
                    .as_ref()
                    .expect("installed model provider")
                    .call1(
                        py,
                        (Py::new(
                            py,
                            PyWorkflowClassifier {
                                inner: copied_model(current).map_err(native_error)?,
                            },
                        )?,),
                    )?;
                let value = value.extract::<PyRef<'_, PyWorkflowClassifier>>(py)?;
                if value.inner.training_data().is_none() {
                    return Err(PyValueError::new_err(
                        "model_snapshotter must return an independently fitted WorkflowClassifier",
                    ));
                }
                copied_model(&value.inner).map_err(native_error)
            }),
        )
    };
    let mut base_trace = |record: &Iteration| {
        callback_result(
            &errors,
            Python::attach(|py| {
                let value = callbacks
                    .trace_sink
                    .as_ref()
                    .expect("installed base trace")
                    .call1(py, (iteration_result(py, record)?,))?;
                require_none(value.bind(py), "trace_sink")
            }),
        )
    };
    let mut enriched_trace = |event: &MappingLearningEvent<
        '_,
        Model,
        ArrayD<f64>,
        ClassifierBoundaryDiagnostics,
        Py<PyAny>,
    >| {
        callback_result(
            &errors,
            Python::attach(|py| {
                let record = PyDict::new(py);
                record.set_item("round", iteration_result(py, event.round)?)?;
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
    let mut native = LearningWorkflowCallbacks::default();
    if callbacks.initial_sampler.is_some() {
        native.initial_sampler = Some(&mut initial_sampler);
    }
    if callbacks.fitter.is_some() {
        native.fitter = Some(&mut fitter);
    }
    if callbacks.parameter_snapshotter.is_some() {
        native.parameter_snapshotter = Some(&mut parameters);
    }
    if callbacks.model_snapshotter.is_some()
        || matches!(
            options.snapshot.mode,
            LearningSnapshotMode::FullModels | LearningSnapshotMode::Checkpoints
        )
    {
        native.model_snapshotter = Some(&mut snapshot);
    }
    if callbacks.trace_sink.is_some() {
        native.trace_sink = Some(&mut base_trace);
    }
    let mut strategy = ClassifierBoundaryStrategy {
        options: settings,
        ..Default::default()
    };
    if sampler.is_some() {
        strategy.sampler = Some(&mut pool_sampler);
    }
    let evaluator = |rows: ArrayView2<'_, f64>| self::evaluate(&evaluate, &errors, rows);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = designopt_surrogate::train_classifier_workflow(
        || Ok(model.inner.classifier().clone()),
        evaluator,
        &bounds.inner,
        &limits.inner,
        initial,
        &mut strategy,
        &options,
        MappingLearningCallbacks {
            learning: native,
            trace_sink: if trace.is_some() {
                Some(&mut enriched_trace)
            } else {
                None
            },
        },
        choice,
        &mut rng,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    mapping_result(py, result.map_err(native_error)?, |record| {
        learning_result(py, record)
    })
}

/// Register the classifier learning bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWorkflowClassifier>()?;
    module.add_class::<PyClassificationPredicate>()?;
    module.add_function(wrap_pyfunction!(train_classifier_workflow, module)?)?;
    Ok(())
}
