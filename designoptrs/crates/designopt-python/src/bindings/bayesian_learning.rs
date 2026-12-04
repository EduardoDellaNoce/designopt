//! Bayesian learning workflow (one uncertainty maximum per output) and the shared lifecycle callbacks.

use super::acquisition::optimizer_options;
use super::callback_surrogate::{BindingModel, ModelTemplate, model_to_python};
use super::core_evaluation::callback_array;
use super::learning::evaluate;
use super::learning_workflow::{
    callback_result, initialization, iteration_with_state, require_none, workflow_options_from,
    workflow_with_state,
};
use super::scalars::{StrictReal, checked_extract};
use super::surrogate_optimal_sampling::{optimizer_controls, trial_from_python, trial_result};
use super::{PyDesignBox, RealArray1, RealArray2, native_error};
use designopt_core::choice_names::unknown_choice;
use designopt_core::{DesignBox, Result};
use designopt_surrogate::{
    BayesianOptimizationBatch, BayesianOptimizationProblem, BayesianOutputSelection,
    BayesianWorkflowOptions, BayesianWorkflowStrategy, LearningFitOperation, LearningFitStage,
    LearningSnapshotMode, LearningSnapshotPolicy, LearningWorkflowCallbacks,
    LearningWorkflowIteration, SamplingNonconvergence, SurrogateModel,
};
use ndarray::{Array2, ArrayD, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{cell::RefCell, rc::Rc};

/// Canonical names of the `nonconvergence` option.
const NONCONVERGENCE: &[&str] = &["use-candidate", "error"];

/// The optional lifecycle callbacks that several learning workflows share.
#[derive(Default)]
pub(super) struct WorkflowCallbacks {
    pub(super) initial_sampler: Option<Py<PyAny>>,
    pub(super) fitter: Option<Py<PyAny>>,
    pub(super) parameter_snapshotter: Option<Py<PyAny>>,
    pub(super) model_snapshotter: Option<Py<PyAny>>,
    pub(super) trace_sink: Option<Py<PyAny>>,
}

/// Read the shared lifecycle callbacks of a `callbacks` dictionary; an unknown name raises `ValueError`.
pub(super) fn workflow_callbacks(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<WorkflowCallbacks> {
    let mut callbacks = WorkflowCallbacks::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            let target = match name.as_str() {
                "initial_sampler" => &mut callbacks.initial_sampler,
                "fitter" => &mut callbacks.fitter,
                "parameter_snapshotter" => &mut callbacks.parameter_snapshotter,
                "model_snapshotter" => &mut callbacks.model_snapshotter,
                "trace_sink" => &mut callbacks.trace_sink,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown lifecycle callback: {name}"
                    )));
                }
            };
            if !value.is_none() {
                require_callable(&value, &name)?;
                *target = Some(value.unbind());
            }
        }
    }
    Ok(callbacks)
}

/// Raise `TypeError` when a callback is not callable.
pub(super) fn require_callable(value: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if !value.is_callable() {
        return Err(PyTypeError::new_err(format!("{name} must be callable")));
    }
    Ok(())
}

/// Call `sampler(bounds, count)` with a (2, dimension) array of lower and upper bounds and copy the sample
/// rows.
pub(super) fn sample(
    callback: &Py<PyAny>,
    region: &DesignBox,
    count: usize,
) -> PyResult<Array2<f64>> {
    Python::attach(|py| {
        let bounds = ndarray::stack(
            ndarray::Axis(0),
            &[region.lower().view(), region.upper().view()],
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(callback
            .call1(py, (bounds.into_pyarray(py), count))?
            .extract::<RealArray2>(py)?
            .0)
    })
}

/// Call `sampler(region, count)` with a `DesignBox` and copy the sample rows.
pub(super) fn sample_box(
    callback: &Py<PyAny>,
    region: &DesignBox,
    count: usize,
) -> PyResult<Array2<f64>> {
    Python::attach(|py| {
        Ok(callback
            .call1(
                py,
                (
                    PyDesignBox {
                        inner: region.clone(),
                    },
                    count,
                ),
            )?
            .extract::<RealArray2>(py)?
            .0)
    })
}

/// Run a native workflow with the shared lifecycle callbacks installed.
///
/// The callback protocols are: `initial_sampler(bounds, count)` returns `count` sample rows (see [`sample`]);
/// `fitter(model, samples, measures, {"operation", "iteration"})` fits `model` in place and returns None;
/// `parameter_snapshotter(model)` returns a real array; `model_snapshotter(model)` returns an independent
/// fitted model; `trace_sink(record)` receives each completed round. Each callback receives copies. Without
/// `model_snapshotter`, the "full-models" and "checkpoints" snapshot modes copy the model natively.
pub(super) fn with_workflow_callbacks<A, T>(
    callbacks: &WorkflowCallbacks,
    snapshot_policy: &LearningSnapshotPolicy,
    errors: Rc<RefCell<Option<PyErr>>>,
    state_result: &impl Fn(Python<'_>, &A) -> PyResult<Py<PyAny>>,
    run: impl FnOnce(&mut LearningWorkflowCallbacks<'_, BindingModel, ArrayD<f64>, A>) -> Result<T>,
) -> PyResult<T> {
    let mut sampler = |region: &DesignBox, count: usize, _rng: &mut dyn RngCore| {
        callback_result(
            &errors,
            sample(
                callbacks
                    .initial_sampler
                    .as_ref()
                    .expect("installed sampler"),
                region,
                count,
            ),
        )
    };
    let mut fitter = |current: &mut BindingModel,
                      samples: ArrayView2<'_, f64>,
                      measures: ArrayView2<'_, f64>,
                      stage: LearningFitStage| {
        let result = callback_result(
            &errors,
            Python::attach(|py| {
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
                let value = callbacks.fitter.as_ref().expect("installed fitter").call1(
                    py,
                    (
                        wrapped.clone_ref(py),
                        samples.to_owned().into_pyarray(py),
                        measures.to_owned().into_pyarray(py),
                        metadata,
                    ),
                )?;
                require_none(value.bind(py), "fitter")?;
                let result = wrapped.extract::<ModelTemplate>(py)?;
                if result.inner.training_data().is_none() {
                    return Err(PyValueError::new_err("fitter must leave a fitted model"));
                }
                Ok(result.inner)
            }),
        )?;
        *current = result;
        Ok(())
    };
    let mut parameters = |current: &BindingModel| {
        callback_result(
            &errors,
            Python::attach(|py| {
                let value = callbacks
                    .parameter_snapshotter
                    .as_ref()
                    .expect("installed parameter provider")
                    .call1(py, (model_to_python(py, current.clone(), errors.clone())?,))?;
                callback_array(value.bind(py))
            }),
        )
    };
    let mut snapshot = |current: &BindingModel| {
        if callbacks.model_snapshotter.is_none() {
            return current.independent_snapshot();
        }
        callback_result(
            &errors,
            Python::attach(|py| {
                let value = callbacks
                    .model_snapshotter
                    .as_ref()
                    .expect("installed model provider")
                    .call1(py, (model_to_python(py, current.clone(), errors.clone())?,))?;
                let result = value.extract::<ModelTemplate>(py)?;
                if result.inner.training_data().is_none() {
                    return Err(PyValueError::new_err(
                        "model_snapshotter must return an independently fitted model",
                    ));
                }
                Ok(result.inner)
            }),
        )
    };
    let mut trace = |record: &LearningWorkflowIteration<BindingModel, ArrayD<f64>, A>| {
        callback_result(
            &errors,
            Python::attach(|py| {
                let value = callbacks
                    .trace_sink
                    .as_ref()
                    .expect("installed trace")
                    .call1(
                        py,
                        (iteration_with_state(
                            py,
                            record,
                            errors.clone(),
                            state_result,
                        )?,),
                    )?;
                require_none(value.bind(py), "trace_sink")
            }),
        )
    };
    let mut native = LearningWorkflowCallbacks::default();
    if callbacks.initial_sampler.is_some() {
        native.initial_sampler = Some(&mut sampler);
    }
    if callbacks.fitter.is_some() {
        native.fitter = Some(&mut fitter);
    }
    if callbacks.parameter_snapshotter.is_some() {
        native.parameter_snapshotter = Some(&mut parameters);
    }
    if callbacks.model_snapshotter.is_some()
        || matches!(
            snapshot_policy.mode,
            LearningSnapshotMode::FullModels | LearningSnapshotMode::Checkpoints
        )
    {
        native.model_snapshotter = Some(&mut snapshot);
    }
    if callbacks.trace_sink.is_some() {
        native.trace_sink = Some(&mut trace);
    }
    let result = run(&mut native);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Parse the `strategy_options` of `train_bayesian_workflow`; an unknown key raises `ValueError`.
fn bayesian_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<BayesianWorkflowOptions> {
    let mut options = BayesianWorkflowOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "starts_per_output" => options.starts_per_output = checked_extract(&value)?,
                "optimizer" => {
                    options.optimizer = optimizer_options(Some(value.cast::<PyDict>()?))?
                }
                "retain_diagnostics" => options.retain_diagnostics = checked_extract(&value)?,
                "nonconvergence" => {
                    let given = value.extract::<String>()?;
                    options.nonconvergence =
                        match designopt_core::choice!(given.as_str(), NONCONVERGENCE) {
                            Some("use-candidate") => SamplingNonconvergence::UseCandidate,
                            Some("error") => SamplingNonconvergence::Error,
                            _ => {
                                return Err(PyValueError::new_err(unknown_choice(
                                    "nonconvergence",
                                    &given,
                                    NONCONVERGENCE,
                                )));
                            }
                        }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown Bayesian strategy option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy the effective strategy options, with the acquisition optimizer options.
fn bayesian_options_result<'py>(
    py: Python<'py>,
    options: &BayesianWorkflowOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("starts_per_output", options.starts_per_output)?;
    result.set_item("optimizer", optimizer_controls(py, &options.optimizer)?)?;
    result.set_item(
        "nonconvergence",
        match options.nonconvergence {
            SamplingNonconvergence::UseCandidate => "use-candidate",
            SamplingNonconvergence::Error => "error",
        },
    )?;
    result.set_item("retain_diagnostics", options.retain_diagnostics)?;
    Ok(result)
}

/// Parse the final report of a batch optimizer; a missing convergence or count stays unavailable, not zero.
fn batch_from_python(dictionary: &Bound<'_, PyDict>) -> PyResult<BayesianOptimizationBatch> {
    let designs = dictionary
        .get_item("designs")?
        .ok_or_else(|| PyValueError::new_err("Bayesian optimizer report requires designs"))?
        .extract::<RealArray2>()?
        .0;
    let mut result = BayesianOptimizationBatch::coordinates(designs);
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "designs" => {}
            "objective" => {
                result.objective = if value.is_none() {
                    None
                } else {
                    Some(value.extract::<RealArray1>()?.0)
                }
            }
            "converged" => result.converged = checked_extract(&value)?,
            "reported_query_rows" => result.reported_query_rows = checked_extract(&value)?,
            "iterations" => result.iterations = checked_extract(&value)?,
            "status_codes" => result.status_codes = checked_extract(&value)?,
            "trials" => {
                result.trials = if value.is_none() {
                    None
                } else {
                    Some(
                        value
                            .try_iter()?
                            .map(|item| {
                                let item = item?;
                                trial_from_python(item.cast::<PyDict>()?)
                            })
                            .collect::<PyResult<_>>()?,
                    )
                }
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown Bayesian optimizer report field: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Run a Python batch optimizer as a generator: it yields query rows, receives their acquisition values, and
/// returns its report dictionary. A function that returns the report directly is also accepted.
///
/// The acquisition is a native borrow that cannot outlive this call, so the optimizer reaches it only
/// through these requests.
fn batch_optimize(
    py: Python<'_>,
    callback: &Py<PyAny>,
    problem: &mut BayesianOptimizationProblem<'_>,
) -> PyResult<BayesianOptimizationBatch> {
    let iterator = callback.call1(
        py,
        (
            problem.starts.to_owned().into_pyarray(py),
            PyDesignBox {
                inner: problem.bounds.clone(),
            },
            optimizer_controls(py, problem.options)?,
        ),
    )?;
    if let Ok(report) = iterator.bind(py).cast::<PyDict>() {
        return batch_from_python(report);
    }
    let mut request = iterator.call_method0(py, "__next__");
    loop {
        let rows = match request {
            Ok(rows) => rows.extract::<RealArray2>(py)?,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                return batch_from_python(error.value(py).getattr("value")?.cast::<PyDict>()?);
            }
            Err(error) => return Err(error),
        };
        let values = problem
            .acquisition
            .evaluate(rows.as_array())
            .map_err(native_error)?;
        request = iterator.call_method1(py, "send", (values.into_pyarray(py),));
    }
}

/// Copy a batch optimizer report with its retained trials; reported counts are not taken as measured work.
fn batch_result<'py>(
    py: Python<'py>,
    record: &BayesianOptimizationBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("designs", record.designs.to_owned().into_pyarray(py))?;
    result.set_item(
        "objective",
        record
            .objective
            .as_ref()
            .map(|values| values.to_owned().into_pyarray(py)),
    )?;
    result.set_item("converged", record.converged)?;
    result.set_item("reported_query_rows", record.reported_query_rows)?;
    result.set_item("iterations", record.iterations)?;
    result.set_item("status_codes", &record.status_codes)?;
    result.set_item(
        "trials",
        record
            .trials
            .as_ref()
            .map(|records| {
                let result = PyList::empty(py);
                for record in records {
                    result.append(trial_result(py, record)?)?;
                }
                PyResult::Ok(result)
            })
            .transpose()?,
    )?;
    Ok(result)
}

/// Copy the strategy state of one round: per output, the starts, the optimizer result, the recomputed
/// acquisition, the selected designs, and the call counts.
pub(super) fn bayesian_state_result(
    py: Python<'_>,
    records: &Vec<BayesianOutputSelection>,
) -> PyResult<Py<PyAny>> {
    let result = PyList::empty(py);
    for record in records {
        let item = PyDict::new(py);
        item.set_item("output", record.output)?;
        item.set_item(
            "effective_options",
            bayesian_options_result(py, &record.effective_options)?,
        )?;
        item.set_item(
            "starts",
            record
                .starts
                .as_ref()
                .map(|values| values.to_owned().into_pyarray(py)),
        )?;
        item.set_item(
            "optimization",
            record
                .optimization
                .as_ref()
                .map(|value| batch_result(py, value))
                .transpose()?,
        )?;
        item.set_item(
            "acquisition",
            record
                .acquisition
                .as_ref()
                .map(|values| values.to_owned().into_pyarray(py)),
        )?;
        item.set_item(
            "selected_designs",
            record.selected_designs.to_owned().into_pyarray(py),
        )?;
        item.set_item("sampler_calls", record.sampler_calls)?;
        item.set_item("optimizer_calls", record.optimizer_calls)?;
        item.set_item("eligible_refinements", record.eligible_refinements)?;
        item.set_item("elapsed_seconds", record.elapsed_seconds)?;
        result.append(item)?;
    }
    Ok(result.into_any().unbind())
}

/// Return the initial sampling region: `initial_region` grown by `growth`, clipped to `bounds`.
///
/// Each face moves outward by `growth` times the width of `bounds` in its coordinate. `initial_region` None
/// selects `bounds`. `growth` (default 0.1) is a finite nonnegative real number. Raises `ValueError` for
/// invalid inputs.
#[pyfunction]
#[pyo3(
    signature=(bounds, initial_region=None, growth=StrictReal(0.1)),
    text_signature = "(bounds, initial_region=None, growth=0.1)"
)]
fn grown_initial_sampling_region(
    bounds: &PyDesignBox,
    initial_region: Option<&PyDesignBox>,
    growth: StrictReal,
) -> PyResult<PyDesignBox> {
    Ok(PyDesignBox {
        inner: designopt_surrogate::grown_initial_sampling_region(
            &bounds.inner,
            initial_region.map(|value| &value.inner),
            growth.0,
        )
        .map_err(native_error)?,
    })
}

/// Learn a surrogate by adding, per output, the design of largest predicted uncertainty in each round.
///
/// The parameters `model`, `evaluate`, `bounds`, `initialization`, `initial_designs`, `initial_measures`,
/// `initial_region`, `options`, `callbacks`, and `seed` are those of `train_learning_workflow`;
/// `callbacks` has no `training_weight_function`. `options` overrides a Bayesian profile of the defaults:
/// `fit_policy` "append-update", `batch_policy` "all-proposals", and `retain_empty_rounds` and
/// `retain_accepted_training_rows` True. With "sample", the initial region is
/// `grown_initial_sampling_region(bounds, initial_region, initial_region_growth)`.
///
/// `strategy_options`: `starts_per_output` (default 10), `optimizer` (the options of
/// `optimize_acquisition`), `nonconvergence` ("use-candidate", the default, keeps a nonconverged bounded
/// candidate; "error" raises), and `retain_diagnostics` (default True).
/// `sampler(region, count)` returns exactly `count` finite rows inside `region`. `optimizer(starts, bounds,
/// options)` returns a report dict with one finite row per start in `designs`, or is a generator that
/// yields query rows and receives their acquisition values. The default optimizer is a bounded coordinate
/// pattern search, so no result is a certified global maximum.
#[pyfunction]
#[pyo3(signature=(model, evaluate, bounds, *, initialization="sample", initial_designs=None, initial_measures=None, initial_region=None, initial_region_growth=None, options=None, strategy_options=None, callbacks=None, sampler=None, optimizer=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent scientific collaborators and initialization routes visible."
)]
fn train_bayesian_workflow<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    evaluate: Py<PyAny>,
    bounds: &PyDesignBox,
    initialization: &str,
    initial_designs: Option<RealArray2>,
    initial_measures: Option<RealArray2>,
    initial_region: Option<&PyDesignBox>,
    initial_region_growth: Option<StrictReal>,
    options: Option<&Bound<'py, PyDict>>,
    strategy_options: Option<&Bound<'py, PyDict>>,
    callbacks: Option<&Bound<'py, PyDict>>,
    sampler: Option<Py<PyAny>>,
    optimizer: Option<Py<PyAny>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let initialization =
        designopt_core::choice!(initialization, ["sample"]).unwrap_or(initialization);
    require_callable(evaluate.bind(py), "evaluate")?;
    for (name, callback) in [("sampler", &sampler), ("optimizer", &optimizer)] {
        if let Some(callback) = callback {
            require_callable(callback.bind(py), name)?;
        }
    }
    let settings = bayesian_options(strategy_options)?;
    let options = workflow_options_from(settings.learning_options(), options)?;
    let callbacks = workflow_callbacks(callbacks)?;
    if initialization != "sample"
        && (callbacks.initial_sampler.is_some() || initial_region_growth.is_some())
    {
        return Err(PyValueError::new_err(
            "initial_sampler and initial_region_growth require initialization=sample",
        ));
    }
    let region = if initialization == "sample" {
        Some(PyDesignBox {
            inner: designopt_surrogate::grown_initial_sampling_region(
                &bounds.inner,
                initial_region.map(|value| &value.inner),
                initial_region_growth.map_or(0.1, |value| value.0),
            )
            .map_err(native_error)?,
        })
    } else {
        initial_region.map(|value| PyDesignBox {
            inner: value.inner.clone(),
        })
    };
    let initial = self::initialization(
        initialization,
        &model.inner,
        initial_designs,
        initial_measures,
        region.as_ref(),
    )?;
    let errors = model.errors.clone();
    errors.borrow_mut().take();
    let mut sample_callback = |region: &DesignBox, count: usize, _rng: &mut dyn RngCore| {
        callback_result(
            &errors,
            sample_box(sampler.as_ref().expect("installed sampler"), region, count),
        )
    };
    let mut optimizer_callback = |problem: &mut BayesianOptimizationProblem<'_>,
                                  _rng: &mut dyn RngCore| {
        callback_result(
            &errors,
            Python::attach(|py| {
                batch_optimize(
                    py,
                    optimizer.as_ref().expect("installed optimizer"),
                    problem,
                )
            }),
        )
    };
    let mut strategy = BayesianWorkflowStrategy {
        options: settings,
        ..Default::default()
    };
    if sampler.is_some() {
        strategy.sampler = Some(&mut sample_callback);
    }
    if optimizer.is_some() {
        strategy.optimizer = Some(&mut optimizer_callback);
    }
    let evaluator = |rows: ArrayView2<'_, f64>| self::evaluate(&evaluate, &errors, rows);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let record = with_workflow_callbacks(
        &callbacks,
        &options.snapshot,
        errors.clone(),
        &bayesian_state_result,
        |callbacks| {
            designopt_surrogate::train_learning_workflow(
                || Ok(model.inner.clone()),
                evaluator,
                &bounds.inner,
                initial,
                &mut strategy,
                &options,
                callbacks,
                &mut rng,
            )
        },
    )?;
    workflow_with_state(py, record, errors, &bayesian_state_result)
}

/// Register the Bayesian learning workflow bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(grown_initial_sampling_region, module)?)?;
    module.add_function(wrap_pyfunction!(train_bayesian_workflow, module)?)?;
    Ok(())
}
