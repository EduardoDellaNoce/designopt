//! Active learning of a response surrogate or a Boolean classifier.

use super::acquisition::{PyResponseLimits, optimizer_options, selection_result};
use super::callback_surrogate::{BindingModel, ModelTemplate, model_to_python};
use super::classifier::{NativeClassifier, PyClassifier};
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{PyDesignBox, RealArray2, callback_failure, native_error};
use designopt_surrogate::{
    ActiveLearningResult, BayesianUncertaintyStrategy, CandidateStrategy,
    ClassifierActiveLearningOptions, ClassifierActiveLearningResult, ClassifierInitialization,
    ExplorationCandidateStrategy, ExplorationMode, LearningRunOptions, LearningStopReason,
    LimitCandidateStrategy, PredictedRegion, RandomAcquisitionStrategy, SurrogateModel,
    TopDownCandidateStrategy,
};
use ndarray::{Array2, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::{cell::RefCell, rc::Rc};

/// Apply one shared learning-run option of `train_active`, and return true when the key is one of them.
pub(super) fn run_option(
    options: &mut LearningRunOptions,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match name {
        "iterations" => options.iterations = checked_extract(value)?,
        "initial_evaluations" => options.initial_evaluations = checked_extract(value)?,
        "batch_size" => options.batch_size = checked_extract(value)?,
        "max_evaluations" => options.max_evaluations = checked_extract(value)?,
        "allow_repeated_evaluations" => {
            options.allow_repeated_evaluations = checked_extract(value)?
        }
        "retain_history" => options.retain_history = checked_extract(value)?,
        "retain_training_snapshots" => options.retain_training_snapshots = checked_extract(value)?,
        _ => return Ok(false),
    }
    Ok(true)
}

/// Copy the run options that the learning run used.
pub(super) fn run_options_result<'py>(
    py: Python<'py>,
    options: &LearningRunOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("iterations", options.iterations)?;
    result.set_item("initial_evaluations", options.initial_evaluations)?;
    result.set_item("batch_size", options.batch_size)?;
    result.set_item("max_evaluations", options.max_evaluations)?;
    result.set_item(
        "allow_repeated_evaluations",
        options.allow_repeated_evaluations,
    )?;
    result.set_item("retain_history", options.retain_history)?;
    result.set_item(
        "retain_training_snapshots",
        options.retain_training_snapshots,
    )?;
    Ok(result)
}

/// Return the stop reason name: "iterations-completed", "evaluation-budget", or "no-novel-designs".
pub(super) fn stop_reason(value: LearningStopReason) -> &'static str {
    match value {
        LearningStopReason::IterationsCompleted => "iterations-completed",
        LearningStopReason::EvaluationBudget => "evaluation-budget",
        LearningStopReason::NoNovelDesigns => "no-novel-designs",
    }
}

/// Call the Python evaluator with a copy of the design rows and return its response matrix.
///
/// The first Python exception is kept, so that it propagates unchanged.
pub(super) fn evaluate(
    callback: &Py<PyAny>,
    errors: &RefCell<Option<PyErr>>,
    samples: ArrayView2<'_, f64>,
) -> designopt_core::Result<Array2<f64>> {
    Python::attach(|py| {
        match callback
            .call1(py, (samples.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray2>(py))
        {
            Ok(value) => Ok(value.0),
            Err(error) => callback_failure(errors, error),
        }
    })
}

/// Parse a predicted region; an unknown key raises `ValueError`.
///
/// The defaults are `output` 0, `lower` -inf, `upper` +inf, `inside` True, and `allow_region_fallback` False.
pub(super) fn predicted_region(dictionary: &Bound<'_, PyDict>) -> PyResult<PredictedRegion> {
    let mut result = PredictedRegion {
        output: 0,
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
        inside: true,
        allow_region_fallback: false,
    };
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "output" => result.output = checked_extract(&value)?,
            "lower" => result.lower = checked_extract(&value)?,
            "upper" => result.upper = checked_extract(&value)?,
            "inside" => result.inside = checked_extract(&value)?,
            "allow_region_fallback" => result.allow_region_fallback = checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown predicted-region option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Copy a response learning result: observations, evaluation records, optional histories, and work counts.
fn response_result<'py>(
    py: Python<'py>,
    record: ActiveLearningResult<BindingModel>,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "model",
        record
            .model
            .map(|value| model_to_python(py, value, errors))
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
            let history = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("iteration", record.iteration)?;
                item.set_item("selection", selection_result(py, &record.selection)?)?;
                item.set_item(
                    "evaluated_measures",
                    record.evaluated_measures.into_pyarray(py),
                )?;
                item.set_item("evaluated_rows", record.evaluated_rows)?;
                item.set_item("model_fits", record.model_fits)?;
                item.set_item(
                    "training_samples_before_update",
                    record
                        .training_samples_before_update
                        .map(|value| value.into_pyarray(py)),
                )?;
                item.set_item(
                    "training_measures_before_update",
                    record
                        .training_measures_before_update
                        .map(|value| value.into_pyarray(py)),
                )?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
                history.append(item)?;
            }
            PyResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("completed_rounds", record.completed_rounds)?;
    result.set_item("proposal_rounds", record.proposal_rounds)?;
    result.set_item("stop_reason", stop_reason(record.stop_reason))?;
    result.set_item(
        "effective_options",
        run_options_result(py, &record.effective_options)?,
    )?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// Canonical names of `strategy`, matched under the rule of `designopt_core::choice_names`.
const STRATEGY_NAMES: &[&str] = &[
    "uncertainty",
    "distance",
    "limit",
    "top-down",
    "bayesian-uncertainty",
    "custom",
];

/// Train a surrogate `model` by active learning: fit, propose new designs, evaluate them, and repeat.
///
/// `evaluate(designs)` receives a copy of a 2-D array of design rows and returns their response matrix. The
/// initial designs are uniform samples, `initial_designs`, or `initial_designs` with `initial_measures`;
/// supplied observations use no new evaluations.
///
/// Parameters:
/// - `strategy`: "uncertainty" (default), "distance", "limit", "top-down", "bayesian-uncertainty", or
///   "custom". "limit" and "top-down" need `limits`; "custom" needs `acquisition(prediction, designs)`,
///   which returns one score per candidate row.
/// - `options`: the shared run keys `iterations` 30, `initial_evaluations` 10, `batch_size` 1 (not for
///   "bayesian-uncertainty"), `max_evaluations` None, `allow_repeated_evaluations` False, `retain_history`
///   True, and `retain_training_snapshots` False; and the strategy keys `candidate_count` 1000 and
///   `retain_candidates` False (not "bayesian-uncertainty"), `exploration_factor` 0.0 ("limit",
///   "top-down"), `region` None ("uncertainty", "distance", "top-down"), `limit_count` 1 ("top-down"),
///   and `starts_per_output` 10, `optimizer`, and `use_nonconverged_candidates` True
///   ("bayesian-uncertainty").
/// - `seed`: the seed of the random stream (default 0).
///
/// Raises `ValueError` for an unknown key, a key that does not apply to the strategy, `initial_measures`
/// without `initial_designs`, and `limits` or `acquisition` with the wrong strategy.
#[pyfunction]
#[pyo3(signature=(model, evaluate, bounds, *, initial_designs=None, initial_measures=None, strategy="uncertainty", limits=None, options=None, seed=0, acquisition=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep native evaluator, initialization, strategy, budgets, and random stream explicit."
)]
fn train_active<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    evaluate: Py<PyAny>,
    bounds: &PyDesignBox,
    initial_designs: Option<RealArray2>,
    initial_measures: Option<RealArray2>,
    strategy: &str,
    limits: Option<&PyResponseLimits>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    acquisition: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let strategy = designopt_core::choice!(
        strategy,
        [
            "bayesian-uncertainty",
            "top-down",
            "custom",
            "uncertainty",
            "distance",
            "limit"
        ]
    )
    .unwrap_or(strategy);
    let mut run = LearningRunOptions::default();
    let mut candidate_count = 1000;
    let mut retain_candidates = false;
    // Zero exploration ranks candidates by boundary proximity only.
    let mut exploration_factor = 0.0;
    let mut region = None;
    let mut limit_count = 1;
    let mut bayesian = BayesianUncertaintyStrategy::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            // Bayesian uncertainty evaluates one proposal per output, so a row cap has no effect there.
            if name == "batch_size" && strategy == "bayesian-uncertainty" {
                return Err(PyValueError::new_err(format!(
                    "active-learning option {name} does not apply to strategy {strategy}"
                )));
            }
            if run_option(&mut run, &name, &value)? {
                continue;
            }
            let applies = match name.as_str() {
                "candidate_count" | "retain_candidates" => strategy != "bayesian-uncertainty",
                "exploration_factor" => matches!(strategy, "limit" | "top-down"),
                "region" => matches!(strategy, "uncertainty" | "distance" | "top-down"),
                "limit_count" => strategy == "top-down",
                "starts_per_output" | "optimizer" | "use_nonconverged_candidates" => {
                    strategy == "bayesian-uncertainty"
                }
                _ => true,
            };
            if !applies {
                return Err(PyValueError::new_err(format!(
                    "active-learning option {name} does not apply to strategy {strategy}"
                )));
            }
            match name.as_str() {
                "candidate_count" => candidate_count = checked_extract(&value)?,
                "retain_candidates" => retain_candidates = checked_extract(&value)?,
                "exploration_factor" => exploration_factor = checked_extract(&value)?,
                "region" => {
                    region = if value.is_none() {
                        None
                    } else {
                        Some(predicted_region(value.cast::<PyDict>()?)?)
                    }
                }
                "limit_count" => limit_count = checked_extract(&value)?,
                "starts_per_output" => bayesian.starts_per_output = checked_extract(&value)?,
                "optimizer" => {
                    bayesian.optimizer = optimizer_options(Some(value.cast::<PyDict>()?))?
                }
                "use_nonconverged_candidates" => {
                    bayesian.use_nonconverged_candidates = checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown active-learning option: {name}"
                    )));
                }
            }
        }
    }
    if initial_measures.is_some() && initial_designs.is_none() {
        return Err(PyValueError::new_err(
            "initial_measures requires initial_designs",
        ));
    }
    if limits.is_some() && !matches!(strategy, "limit" | "top-down") {
        return Err(PyValueError::new_err(
            "limits require limit or top-down strategy",
        ));
    }
    if acquisition.is_some() && strategy != "custom" {
        return Err(PyValueError::new_err(
            "acquisition callback requires strategy=custom",
        ));
    }
    model.errors.borrow_mut().take();
    let errors = model.errors.clone();
    let mut selected: Box<dyn CandidateStrategy> =
        match designopt_core::choice!(strategy, STRATEGY_NAMES) {
            Some("uncertainty" | "distance") => Box::new(ExplorationCandidateStrategy {
                mode: if strategy == "distance" {
                    ExplorationMode::Distance
                } else {
                    ExplorationMode::Uncertainty
                },
                region,
                candidate_count,
                retain_candidates,
            }),
            Some("limit") => Box::new(LimitCandidateStrategy {
                limits: limits
                    .ok_or_else(|| PyValueError::new_err("limit strategy requires limits"))?
                    .inner
                    .clone(),
                exploration_factor,
                candidate_count,
                retain_candidates,
            }),
            Some("top-down") => Box::new(TopDownCandidateStrategy {
                limit: LimitCandidateStrategy {
                    limits: limits
                        .ok_or_else(|| PyValueError::new_err("top-down strategy requires limits"))?
                        .inner
                        .clone(),
                    exploration_factor,
                    candidate_count,
                    retain_candidates,
                },
                exploration: ExplorationCandidateStrategy {
                    mode: ExplorationMode::Uncertainty,
                    region,
                    candidate_count,
                    retain_candidates,
                },
                limit_count,
            }),
            Some("bayesian-uncertainty") => Box::new(bayesian),
            Some("custom") => {
                let callback = acquisition
                    .ok_or_else(|| PyValueError::new_err("custom strategy requires acquisition"))?;
                let failures = errors.clone();
                Box::new(RandomAcquisitionStrategy {
                    candidate_count,
                    retain_candidates,
                    acquisition: move |model: &dyn SurrogateModel, samples: ArrayView2<'_, f64>| {
                        let prediction = model.predict_latent(samples)?;
                        Python::attach(|py| {
                            match callback
                                .call1(
                                    py,
                                    (
                                        PyPrediction { inner: prediction },
                                        samples.to_owned().into_pyarray(py),
                                    ),
                                )
                                .and_then(|value| value.extract::<super::RealArray1>(py))
                            {
                                Ok(value) => Ok(value.0),
                                Err(error) => callback_failure(&failures, error),
                            }
                        })
                    },
                })
            }
            _ => {
                return Err(PyValueError::new_err(
                    designopt_core::choice_names::unknown_choice(
                        "strategy",
                        strategy,
                        STRATEGY_NAMES,
                    ),
                ));
            }
        };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let template = model.inner.clone();
    let evaluator = |samples: ArrayView2<'_, f64>| self::evaluate(&evaluate, &errors, samples);
    let result = match (initial_designs, initial_measures) {
        (Some(samples), Some(measures)) => designopt_surrogate::train_from_observations(
            || template.clone(),
            evaluator,
            &bounds.inner,
            samples.as_array(),
            measures.as_array(),
            selected.as_mut(),
            &run,
            &mut rng,
            None,
        ),
        (Some(samples), None) => designopt_surrogate::train_active(
            || template.clone(),
            evaluator,
            &bounds.inner,
            samples.as_array(),
            selected.as_mut(),
            &run,
            &mut rng,
        ),
        (None, None) => designopt_surrogate::train_with_initial_sampling(
            || template.clone(),
            evaluator,
            &bounds.inner,
            selected.as_mut(),
            &run,
            &mut rng,
        ),
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "initial_measures requires initial_designs",
            ));
        }
    };
    let record = model.finish(result)?;
    response_result(py, record, errors)
}

/// Copy a classifier learning result: responses, Boolean labels, boundary records, and work counts.
fn classifier_result<'py>(
    py: Python<'py>,
    record: ClassifierActiveLearningResult<NativeClassifier>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "predicate",
        super::classifier_learning::PyClassificationPredicate {
            inner: record.predicate.clone(),
        },
    )?;
    result.set_item("model", record.model.map(|inner| PyClassifier { inner }))?;
    result.set_item("design_samples", record.design_samples.into_pyarray(py))?;
    result.set_item("measures", record.measures.into_pyarray(py))?;
    result.set_item("labels", record.labels.into_pyarray(py))?;
    result.set_item(
        "evaluation_ledger",
        record.evaluation_ledger.into_pyarray(py),
    )?;
    let history = record
        .history
        .map(|records| {
            let history = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("iteration", record.iteration)?;
                item.set_item(
                    "evaluated_designs",
                    record.evaluated_designs.into_pyarray(py),
                )?;
                item.set_item(
                    "evaluated_measures",
                    record.evaluated_measures.into_pyarray(py),
                )?;
                item.set_item("evaluated_labels", record.evaluated_labels.into_pyarray(py))?;
                item.set_item(
                    "decision_before_update",
                    record.decision_before_update.into_pyarray(py),
                )?;
                item.set_item(
                    "candidates",
                    record.candidates.map(|value| value.into_pyarray(py)),
                )?;
                item.set_item(
                    "candidate_decisions",
                    record
                        .candidate_decisions
                        .map(|value| value.into_pyarray(py)),
                )?;
                item.set_item("candidate_pools", record.candidate_pools)?;
                item.set_item("predictor_rows", record.predictor_rows)?;
                item.set_item("skipped_known_candidates", record.skipped_known_candidates)?;
                item.set_item("evaluated_rows", record.evaluated_rows)?;
                item.set_item("model_fits", record.model_fits)?;
                item.set_item(
                    "training_samples_before_update",
                    record
                        .training_samples_before_update
                        .map(|value| value.into_pyarray(py)),
                )?;
                item.set_item(
                    "training_labels_before_update",
                    record
                        .training_labels_before_update
                        .map(|value| value.into_pyarray(py)),
                )?;
                item.set_item("elapsed_seconds", record.elapsed_seconds)?;
                history.append(item)?;
            }
            PyResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item("evaluated_rows", record.evaluated_rows)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("completed_rounds", record.completed_rounds)?;
    result.set_item("proposal_rounds", record.proposal_rounds)?;
    result.set_item("candidate_pools", record.candidate_pools)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("stop_reason", stop_reason(record.stop_reason))?;
    let options = run_options_result(py, &record.effective_options.run)?;
    options.set_item("candidate_count", record.effective_options.candidate_count)?;
    options.set_item(
        "retain_candidates",
        record.effective_options.retain_candidates,
    )?;
    result.set_item("effective_options", options)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result)
}

/// Train a Boolean `classifier` by active learning; a design is labeled good when its responses meet `limits`.
///
/// The limits are inclusive. The classifier boundary margin ranks the candidates; it is not an error
/// probability. `evaluate` and the initial designs are as for `train_active`. `options` takes the shared
/// run keys of `train_active` and `candidate_count` 1000 and `retain_candidates` False. Raises `ValueError`
/// for an unknown key and for `initial_measures` without `initial_designs`.
#[pyfunction]
#[pyo3(signature=(classifier, evaluate, bounds, limits, *, initial_designs=None, initial_measures=None, options=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep classifier, evaluator, initialization, physical limits, and budgets explicit."
)]
fn train_classifier_active<'py>(
    py: Python<'py>,
    classifier: &PyClassifier,
    evaluate: Py<PyAny>,
    bounds: &PyDesignBox,
    limits: &PyResponseLimits,
    initial_designs: Option<RealArray2>,
    initial_measures: Option<RealArray2>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let mut settings = ClassifierActiveLearningOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            if run_option(&mut settings.run, &name, &value)? {
                continue;
            }
            match name.as_str() {
                "candidate_count" => settings.candidate_count = checked_extract(&value)?,
                "retain_candidates" => settings.retain_candidates = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown classifier-learning option: {name}"
                    )));
                }
            }
        }
    }
    let initialization = match (&initial_designs, &initial_measures) {
        (None, None) => ClassifierInitialization::Uniform,
        (Some(samples), None) => ClassifierInitialization::Designs(samples.as_array()),
        (Some(samples), Some(measures)) => ClassifierInitialization::Observations {
            samples: samples.as_array(),
            measures: measures.as_array(),
        },
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "initial_measures requires initial_designs",
            ));
        }
    };
    let errors = RefCell::new(None);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = designopt_surrogate::train_classifier_active(
        || classifier.inner.clone(),
        |samples| self::evaluate(&evaluate, &errors, samples),
        &bounds.inner,
        &limits.inner,
        initialization,
        &settings,
        &mut rng,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    classifier_result(py, result.map_err(native_error)?)
}

/// Register the active learning bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(train_active, module)?)?;
    module.add_function(wrap_pyfunction!(train_classifier_active, module)?)?;
    Ok(())
}
