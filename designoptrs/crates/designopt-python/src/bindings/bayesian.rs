//! Bind native Gaussian-process Bayesian optimization with Python sampling, acquisition, and model collaborators.
//!
//! Behavior: `bayesian_optimization` binds a Python objective, a finite `DesignBox`, and optional Python
//! residuals to the native solver. Python can replace the sampler, the acquisition, the acquisition
//! optimizer, the exploration schedule, the model trainer, and the stop decision. Without them the native
//! uniform sampler, expected improvement, the native SQP acquisition search, halving, and the native
//! Gaussian-process fit run. Fitted native models reach Python as `BayesianSurrogate` objects with `predict`
//! and read-only fitted hyperparameters. `fit_bayesian_model` gives Python the native built-in fit, so a
//! Python `model_trainer` can run it with the warm start of its fit context.
//!
//! Theory: a Python object can outlive the call that receives it, so it cannot hold a native borrow
//! without `unsafe` code. (1) The native solver gives a custom acquisition, and the fit context of a
//! trainer, a shared handle (`Rc`) to a model, not a borrow. The binding gives Python the caller's own object
//! for a model that the caller's `model_trainer` returned (a Python model or a `BayesianSurrogate`), and
//! otherwise a `BayesianSurrogate` that shares the native model. A weak registry of the trainer models of
//! this call finds the caller's object; it compares data addresses of live models only, so a reused address
//! of a dropped model never matches. Without a `model_trainer`, the native solver fits every model with its
//! built-in fit, including the warm start of `warm_start_hyperparameters`. (2) The native solver lends an
//! acquisition problem to the acquisition optimizer only for one call. A custom acquisition optimizer is
//! therefore a generator, the request protocol of the derivative providers: it yields design vectors and
//! receives the negative acquisition, or yields `("constraints", design)` and receives
//! `ConstraintResiduals`, and it returns the design or the output record. The native solver then counts
//! every request as it counts its own.
//!
//! Modeled feasibility (`modeled_feasibility`) records its feasibility models in
//! `previous_feasibility_model` as a `FeasibilityModel` object. Its `probability` method gives the
//! probability of feasibility of design rows with the models of that iteration, so a caller can redraw
//! the exact score that the search optimized.

use super::constrained::PyConstraintResiduals;
use super::{
    PyDesignBox, RealArray1, RealArray2, RealArrayDyn, callback_failure, counts_to_python,
    native_error,
};
use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::bayesian::{
    AcquisitionFunction, AcquisitionOptimizerOutput, AcquisitionProblem, BayesianCallbacks,
    BayesianFitContext, BayesianIteration, BayesianOptimizationResult, BayesianOptions,
    FeasibilityModel, GaussianBasis, GaussianKernel, GaussianProcess, GaussianProcessPrediction,
    SamplingPhase, SurrogateModel, UncertaintyKind, bayesian_optimization_with_callbacks,
};
use designopt_point::constrained::{ConstraintTolerances, NonlinearConstraints};
use designopt_point::population::PopulationProblem;
use ndarray::{Array1, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyStopIteration, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;
use std::rc::{Rc, Weak};

/// Read one exact uncertainty name: `response` (with observation noise) or `latent` (noise-free).
fn uncertainty_kind(name: &str) -> PyResult<UncertaintyKind> {
    UncertaintyKind::from_name(name)
        .ok_or_else(|| PyValueError::new_err("uncertainty_kind must be response or latent"))
}

/// Read Bayesian optimization controls, keeping the native default of each omitted key.
///
/// Input: None or a dictionary with the `BayesianOptions` fields (`max_iterations`, `initial_evaluations`,
/// `trial_batch_size`, `evaluate_from_batch`, `initial_exploration`, `objective_threshold`,
/// `constraint_tolerance`, `allow_repeated_evaluations`, `use_surrogate_constraints`, `kernel`, `basis`,
/// `rational_quadratic_alpha`, `kernel_length_scale`, `signal_variance`, `noise`, `fit_hyperparameters`,
/// `noise_standard_deviation_lower_bound`, `hyperparameter_max_iterations`, `acquisition_max_iterations`,
/// `max_training_samples`, `reevaluate_final_candidate`, `retain_surrogates`, `retain_trial_points`,
/// `history_stride`, `history_limit`, `max_evaluations`, `modeled_feasibility`, `max_model_fits`,
/// `max_acquisition_rows`, `warm_start_hyperparameters`). The call owns the run ledger, so the record has no
/// `evaluation_ledger`. Output: the native options. Unknown keys raise
/// `ValueError("unknown bayesian option: <name>")`; the native solver validates the values.
pub(super) fn bayesian_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<BayesianOptions> {
    use super::scalars::checked_extract as value_of;
    let mut options = BayesianOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "max_iterations" => options.max_iterations = value_of(&value)?,
            "initial_evaluations" => options.initial_evaluations = value_of(&value)?,
            "trial_batch_size" => options.trial_batch_size = value_of(&value)?,
            "evaluate_from_batch" => options.evaluate_from_batch = value_of(&value)?,
            "initial_exploration" => options.initial_exploration = value_of(&value)?,
            "objective_threshold" => options.objective_threshold = value_of(&value)?,
            "constraint_tolerance" => options.constraint_tolerance = value_of(&value)?,
            "allow_repeated_evaluations" => options.allow_repeated_evaluations = value_of(&value)?,
            "use_surrogate_constraints" => options.use_surrogate_constraints = value_of(&value)?,
            "kernel" => {
                let text: String = value_of(&value)?;
                options.kernel = GaussianKernel::from_name(&text).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "kernel",
                        &text,
                        &GaussianKernel::ALL.map(GaussianKernel::as_str),
                    ))
                })?
            }
            "basis" => {
                let text: String = value_of(&value)?;
                options.basis = GaussianBasis::from_name(&text).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "basis",
                        &text,
                        &GaussianBasis::ALL.map(GaussianBasis::as_str),
                    ))
                })?
            }
            "rational_quadratic_alpha" => options.rational_quadratic_alpha = value_of(&value)?,
            "kernel_length_scale" => options.kernel_length_scale = value_of(&value)?,
            "signal_variance" => options.signal_variance = value_of(&value)?,
            "noise" => options.noise = value_of(&value)?,
            "fit_hyperparameters" => options.fit_hyperparameters = value_of(&value)?,
            "noise_standard_deviation_lower_bound" => {
                options.noise_standard_deviation_lower_bound = value_of(&value)?
            }
            "hyperparameter_max_iterations" => {
                options.hyperparameter_max_iterations = value_of(&value)?
            }
            "acquisition_max_iterations" => options.acquisition_max_iterations = value_of(&value)?,
            "max_training_samples" => options.max_training_samples = value_of(&value)?,
            "reevaluate_final_candidate" => options.reevaluate_final_candidate = value_of(&value)?,
            "retain_surrogates" => options.retain_surrogates = value_of(&value)?,
            "retain_trial_points" => options.retain_trial_points = value_of(&value)?,
            "history_stride" => options.history_stride = value_of(&value)?,
            "history_limit" => options.history_limit = value_of(&value)?,
            "max_evaluations" => options.max_evaluations = value_of(&value)?,
            "modeled_feasibility" => options.modeled_feasibility = value_of(&value)?,
            "max_model_fits" => options.max_model_fits = value_of(&value)?,
            "max_acquisition_rows" => options.max_acquisition_rows = value_of(&value)?,
            "warm_start_hyperparameters" => options.warm_start_hyperparameters = value_of(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown bayesian option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Copy the effective Bayesian controls into a new `BayesianOptions` dictionary (without the run ledger).
fn options_to_python<'py>(
    py: Python<'py>,
    options: &BayesianOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("max_iterations", options.max_iterations)?;
    item.set_item("initial_evaluations", options.initial_evaluations)?;
    item.set_item("trial_batch_size", options.trial_batch_size)?;
    item.set_item("evaluate_from_batch", options.evaluate_from_batch)?;
    item.set_item("initial_exploration", options.initial_exploration)?;
    item.set_item("objective_threshold", options.objective_threshold)?;
    item.set_item("constraint_tolerance", options.constraint_tolerance)?;
    item.set_item(
        "allow_repeated_evaluations",
        options.allow_repeated_evaluations,
    )?;
    item.set_item(
        "use_surrogate_constraints",
        options.use_surrogate_constraints,
    )?;
    item.set_item("kernel", options.kernel.as_str())?;
    item.set_item("basis", options.basis.as_str())?;
    item.set_item("rational_quadratic_alpha", options.rational_quadratic_alpha)?;
    item.set_item("kernel_length_scale", options.kernel_length_scale)?;
    item.set_item("signal_variance", options.signal_variance)?;
    item.set_item("noise", options.noise)?;
    item.set_item("fit_hyperparameters", options.fit_hyperparameters)?;
    item.set_item(
        "noise_standard_deviation_lower_bound",
        options.noise_standard_deviation_lower_bound,
    )?;
    item.set_item(
        "hyperparameter_max_iterations",
        options.hyperparameter_max_iterations,
    )?;
    item.set_item(
        "acquisition_max_iterations",
        options.acquisition_max_iterations,
    )?;
    item.set_item("max_training_samples", options.max_training_samples)?;
    item.set_item(
        "reevaluate_final_candidate",
        options.reevaluate_final_candidate,
    )?;
    item.set_item("retain_surrogates", options.retain_surrogates)?;
    item.set_item("retain_trial_points", options.retain_trial_points)?;
    item.set_item("history_stride", options.history_stride)?;
    item.set_item("history_limit", options.history_limit)?;
    item.set_item("max_evaluations", options.max_evaluations)?;
    item.set_item("modeled_feasibility", options.modeled_feasibility)?;
    item.set_item("max_model_fits", options.max_model_fits)?;
    item.set_item("max_acquisition_rows", options.max_acquisition_rows)?;
    item.set_item(
        "warm_start_hyperparameters",
        options.warm_start_hyperparameters,
    )?;
    Ok(item)
}

/// Copy one prediction as `{mean, standard_deviation, uncertainty_kind}`, one entry per query row.
fn prediction_to_python<'py>(
    py: Python<'py>,
    prediction: &GaussianProcessPrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("mean", prediction.mean().to_owned().into_pyarray(py))?;
    item.set_item(
        "standard_deviation",
        prediction.standard_deviation().to_owned().into_pyarray(py),
    )?;
    item.set_item("uncertainty_kind", prediction.uncertainty_kind().as_str())?;
    Ok(item)
}

/// Fitted native Gaussian-process model of a Bayesian optimization run, shared with its records.
///
/// Results, iteration records, custom acquisitions, and fit contexts hold it, and `fit_bayesian_model`
/// returns it; it has no constructor. `predict` returns the predictive mean and standard deviation of
/// design rows. The read-only properties `length_scale`, `signal_variance`, `noise`, and
/// `rational_quadratic_alpha` give the fitted hyperparameters in standardized units, or None when the
/// shared model is not a native Gaussian process. The model is not thread-safe, so it stays on the
/// creating Python thread.
#[pyclass(name = "BayesianSurrogate", unsendable, module = "designoptrs")]
pub(super) struct PyBayesianSurrogate {
    model: Rc<dyn SurrogateModel>,
}

impl PyBayesianSurrogate {
    /// Return the native Gaussian process of this model, or None for another shared model.
    fn process(&self) -> Option<&GaussianProcess> {
        self.model.gaussian_process()
    }
}

#[pymethods]
impl PyBayesianSurrogate {
    /// Return the positive fitted length scale in standardized design units, or None.
    ///
    /// None means that the shared model is not a native Gaussian process.
    #[getter]
    fn length_scale(&self) -> Option<f64> {
        self.process().map(GaussianProcess::length_scale)
    }

    /// Return the positive fitted signal variance in standardized response units, or None.
    ///
    /// None means that the shared model is not a native Gaussian process.
    #[getter]
    fn signal_variance(&self) -> Option<f64> {
        self.process().map(GaussianProcess::signal_variance)
    }

    /// Return the nonnegative fitted noise variance in standardized response units, or None.
    ///
    /// None means that the shared model is not a native Gaussian process.
    #[getter]
    fn noise(&self) -> Option<f64> {
        self.process().map(GaussianProcess::noise)
    }

    /// Return the positive rational-quadratic shape of the model, or None.
    ///
    /// None means another kernel, or a shared model that is not a native Gaussian process.
    #[getter]
    fn rational_quadratic_alpha(&self) -> Option<f64> {
        self.process()
            .and_then(GaussianProcess::rational_quadratic_alpha)
    }

    /// Return `{mean, standard_deviation, uncertainty_kind}` with one finite entry per design row.
    ///
    /// `points` holds one design per row, shape (n_points, n_variables). `uncertainty_kind` is
    /// "response" (default; includes observation noise) or "latent" (the noise-free process, which the
    /// built-in acquisitions use). Standard deviations are nonnegative.
    #[pyo3(signature = (points, *, uncertainty_kind="response"))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        points: RealArray2,
        uncertainty_kind: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let kind = self::uncertainty_kind(uncertainty_kind)?;
        let prediction = self
            .model
            .predict(points.as_array(), kind)
            .map_err(native_error)?;
        prediction_to_python(py, &prediction)
    }
}

/// A caller model from `model_trainer`: any Python object with `predict(points, *, uncertainty_kind)`.
///
/// `model` is the object that the trainer returned, so the registry can give that object back to Python.
/// For a `BayesianSurrogate`, `native` holds its native model: predictions and `gaussian_process` then come
/// from the native model without a Python call, so they are the predictions of the native model itself.
/// For another object, `predict` calls Python, which returns a dictionary or an object with `mean` and
/// `standard_deviation` (one value per row). The native solver checks the alignment, finiteness, and
/// signs. The first Python exception goes into `errors`, and the solver receives a callback failure.
struct PythonSurrogate {
    model: Py<PyAny>,
    native: Option<Rc<dyn SurrogateModel>>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl SurrogateModel for PythonSurrogate {
    /// Predict with the native model of a `BayesianSurrogate`, or call the Python `predict` with copied
    /// rows and the uncertainty name and copy the two vectors.
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        if let Some(native) = &self.native {
            return native.predict(points, uncertainty_kind);
        }
        Python::attach(|py| {
            let reply = (|| -> PyResult<(Array1<f64>, Array1<f64>)> {
                let keywords = PyDict::new(py);
                keywords.set_item("uncertainty_kind", uncertainty_kind.as_str())?;
                let value = self.model.bind(py).call_method(
                    "predict",
                    (points.to_owned().into_pyarray(py),),
                    Some(&keywords),
                )?;
                let field = |name: &str| -> PyResult<Array1<f64>> {
                    let entry = match value.cast::<PyDict>() {
                        Ok(record) => record.get_item(name)?.ok_or_else(|| {
                            PyValueError::new_err(format!("model prediction needs {name}"))
                        })?,
                        Err(_) => value.getattr(name)?,
                    };
                    Ok(entry.extract::<RealArray1>()?.0)
                };
                Ok((field("mean")?, field("standard_deviation")?))
            })();
            match reply {
                Ok((mean, deviation)) => {
                    GaussianProcessPrediction::new(mean, deviation, uncertainty_kind)
                }
                Err(error) => callback_failure(&self.errors, error),
            }
        })
    }

    /// Return the native Gaussian process of a returned `BayesianSurrogate`, or None.
    fn gaussian_process(&self) -> Option<&GaussianProcess> {
        self.native.as_ref()?.gaussian_process()
    }
}

/// Weak registry of the models that the `model_trainer` of one call returned.
///
/// Each entry keeps the caller's Python object (a Python model or a `BayesianSurrogate`), so a shared
/// model of the caller reaches Python as that object. A model of the built-in fit needs no entry: its
/// shared handle becomes a new `BayesianSurrogate`. The registry holds no strong reference, so it never
/// extends the life of a model that the solver dropped. `errors` is the exception channel of the Python
/// models of the call; a `FeasibilityModel` keeps it to re-raise the exception of a Python model after the
/// call.
#[derive(Default)]
pub(super) struct ModelRegistry {
    python: Vec<Weak<PythonSurrogate>>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

/// Probability of feasibility of one modeled-feasibility iteration: one model per inequality column.
///
/// Behavior: `BayesianIteration["previous_feasibility_model"]` holds it when `retain_surrogates` is true
/// and `modeled_feasibility` is on; it has no constructor. `probability(points)` returns the probability of
/// feasibility (PF) of design rows `(n, d)` as `n` values in `[0, 1]`. `inequality_models` holds the
/// models in column order (the caller's `model_trainer` objects, or `BayesianSurrogate` objects of native
/// fits), and `tolerances` the finite nonnegative column tolerances.
///
/// Theory: for column `j` with latent mean `mu_j`, latent deviation `sigma_j`, and tolerance `t_j`, the
/// column probability is `Phi((t_j - mu_j) / sigma_j)` with the standard normal distribution function
/// `Phi`; a zero deviation gives the indicator `mu_j <= t_j`. PF is the product over the columns, which
/// assumes conditionally independent columns. The solver computed its search score with this record, so
/// PF redraws that score exactly; it guides a search and never certifies feasibility. The models are
/// shared, not copied, so the object stays on the creating Python thread.
#[pyclass(name = "FeasibilityModel", unsendable, module = "designoptrs")]
pub(super) struct PyFeasibilityModel {
    inner: FeasibilityModel,
    models: Vec<Py<PyAny>>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl PyFeasibilityModel {
    /// Keep a native feasibility model with the Python form of each model and the call's error channel.
    fn new(py: Python<'_>, model: &FeasibilityModel, registry: &ModelRegistry) -> PyResult<Self> {
        Ok(Self {
            inner: model.clone(),
            models: model
                .inequality_models
                .iter()
                .map(|inner| registry.shared(py, inner))
                .collect::<PyResult<_>>()?,
            errors: Rc::clone(&registry.errors),
        })
    }
}

#[pymethods]
impl PyFeasibilityModel {
    /// Return the probability of feasibility of each design row, values in `[0, 1]`.
    ///
    /// `points` holds one design per row, shape (n_points, n_variables). Each column model gives its latent
    /// prediction. Errors: `ValueError("mean and standard_deviation must be aligned finite vectors")` for a
    /// Python model prediction with unequal mean and deviation lengths, a NaN or infinite value, or a negative
    /// deviation; `RuntimeError("feasibility models must predict one finite mean and one finite nonnegative
    /// deviation per row")` for aligned vectors with another length than the number of rows of `points`; and
    /// the original exception that the `predict` call of a Python model or the read of its reply raised.
    fn probability<'py>(
        &self,
        py: Python<'py>,
        points: RealArray2,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        match self.inner.probability(points.as_array()) {
            Ok(values) => Ok(values.into_pyarray(py)),
            Err(error) => match self.errors.borrow_mut().take() {
                Some(python_error) => Err(python_error),
                None => Err(native_error(error)),
            },
        }
    }

    /// Return the inequality models in column order: the caller's objects or `BayesianSurrogate` objects.
    #[getter]
    fn inequality_models(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.models
            .iter()
            .map(|model| model.clone_ref(py))
            .collect()
    }

    /// Return a copy of the finite nonnegative tolerance of each inequality column.
    #[getter]
    fn tolerances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.tolerances.to_owned().into_pyarray(py)
    }
}

impl ModelRegistry {
    /// Return the caller's Python object of a live Python model at this data address, or None.
    fn python_object(&self, py: Python<'_>, address: *const ()) -> Option<Py<PyAny>> {
        self.python
            .iter()
            .filter_map(Weak::upgrade)
            .find(|model| std::ptr::addr_eq(Rc::as_ptr(model), address))
            .map(|model| model.model.clone_ref(py))
    }

    /// Return the Python form of a shared model: the caller's object, or a new `BayesianSurrogate`.
    fn shared(&self, py: Python<'_>, model: &Rc<dyn SurrogateModel>) -> PyResult<Py<PyAny>> {
        if let Some(object) = self.python_object(py, Rc::as_ptr(model) as *const ()) {
            return Ok(object);
        }
        Ok(Py::new(
            py,
            PyBayesianSurrogate {
                model: Rc::clone(model),
            },
        )?
        .into_any())
    }

    /// Register a Python model, and drop the entries of models that no longer exist.
    fn add_python(&mut self, model: &Rc<PythonSurrogate>) {
        self.python.retain(|entry| entry.strong_count() > 0);
        self.python.push(Rc::downgrade(model));
    }
}

/// Copy optional constraint tolerances as `{inequality, equality}`.
fn tolerances_to_python<'py>(
    py: Python<'py>,
    tolerances: Option<&ConstraintTolerances>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    tolerances
        .map(|values| {
            let item = PyDict::new(py);
            item.set_item("inequality", values.inequality.to_owned().into_pyarray(py))?;
            item.set_item("equality", values.equality.to_owned().into_pyarray(py))?;
            Ok(item)
        })
        .transpose()
}

/// Copy the fit context of one trainer call as `{"response": {"kind", "column"}, "previous"}`.
///
/// `kind` is "objective", "inequality", or "equality", and `column` the zero-based constraint column (None
/// for the objective). `previous` is None, or the Python form of the previous model of the response: the
/// caller's own object for a model that the trainer returned (the registry finds it), otherwise a
/// `BayesianSurrogate` of the native model.
fn fit_context_to_python<'py>(
    py: Python<'py>,
    context: &BayesianFitContext<'_>,
    registry: &ModelRegistry,
) -> PyResult<Bound<'py, PyDict>> {
    let response = PyDict::new(py);
    response.set_item("kind", context.response.kind_str())?;
    response.set_item("column", context.response.column())?;
    let item = PyDict::new(py);
    item.set_item("response", response)?;
    let previous = context
        .previous
        .map(|model| registry.shared(py, model))
        .transpose()?;
    item.set_item("previous", previous)?;
    Ok(item)
}

/// Copy one acquisition optimizer output; unreported evidence stays None.
fn optimizer_output_to_python<'py>(
    py: Python<'py>,
    output: &AcquisitionOptimizerOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("design", output.design.to_owned().into_pyarray(py))?;
    item.set_item("negative_acquisition", output.negative_acquisition)?;
    item.set_item("converged", output.converged)?;
    item.set_item("termination", output.termination.as_deref())?;
    item.set_item("iterations", output.iterations)?;
    item.set_item("acquisition_evaluations", output.acquisition_evaluations)?;
    Ok(item)
}

/// Copy one retained iteration record; models become Python objects through the registry.
///
/// `acquisition_kind` names the score of `predicted_improvement` (`acquisition`, `feasibility_weighted`, or
/// `feasibility`). `predicted_feasibility` holds the probability of feasibility at the candidates, or None
/// without modeled feasibility. `previous_feasibility_model` is a `FeasibilityModel`, or None.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &BayesianIteration,
    registry: &ModelRegistry,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item("point", record.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item("exploration", record.exploration)?;
    item.set_item(
        "trial_points",
        record.trial_points.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "candidate_points",
        record.candidate_points.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "predicted_improvement",
        record.predicted_improvement.to_owned().into_pyarray(py),
    )?;
    let outputs = PyList::empty(py);
    for output in &record.acquisition_optimizer_outputs {
        outputs.append(optimizer_output_to_python(py, output)?)?;
    }
    item.set_item("acquisition_optimizer_outputs", outputs)?;
    item.set_item(
        "evaluated_points",
        record.evaluated_points.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "evaluated_objectives",
        record.evaluated_objectives.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "surrogate",
        record
            .surrogate
            .as_ref()
            .map(|model| registry.shared(py, model))
            .transpose()?,
    )?;
    item.set_item(
        "previous_surrogate",
        record
            .previous_surrogate
            .as_ref()
            .map(|model| registry.shared(py, model))
            .transpose()?,
    )?;
    item.set_item("previous_best_value", record.previous_best_value)?;
    item.set_item("evaluation_offset", record.evaluation_offset)?;
    item.set_item(
        "acquisition_uncertainty_kind",
        record
            .acquisition_uncertainty_kind
            .map(UncertaintyKind::as_str),
    )?;
    item.set_item("training_sample_count", record.training_sample_count)?;
    item.set_item("acquisition_kind", record.acquisition_kind.as_str())?;
    item.set_item(
        "predicted_feasibility",
        record
            .predicted_feasibility
            .as_ref()
            .map(|values| values.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "previous_feasibility_model",
        record
            .previous_feasibility_model
            .as_ref()
            .map(|model| PyFeasibilityModel::new(py, model, registry))
            .transpose()?,
    )?;
    Ok(item)
}

/// Copy a Bayesian optimization result with every native field; models become Python objects.
///
/// Inputs: the native result and the registry of the call (an empty registry for a `solve` phase, whose
/// models are all native). Output: the `BayesianOptimizationResult` dictionary, with the work counters
/// `model_fits` and `acquisition_rows`. `objective_value`, `initial_objective_value`, `feasible`, and
/// `constraint_violation` stay None where no observation exists.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &BayesianOptimizationResult,
    registry: &ModelRegistry,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item(
        "initial_point",
        result.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("useful_completion", result.useful_completion)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record, registry)?)?;
    }
    item.set_item("history", history)?;
    item.set_item(
        "evaluated_points",
        result.evaluated_points.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "evaluated_objectives",
        result.evaluated_objectives.to_owned().into_pyarray(py),
    )?;
    let residuals = PyList::empty(py);
    for record in &result.evaluated_constraints {
        residuals.append(PyConstraintResiduals {
            inner: record.clone(),
        })?;
    }
    item.set_item("evaluated_constraints", residuals)?;
    item.set_item(
        "constraint_tolerances",
        tolerances_to_python(py, result.constraint_tolerances.as_ref())?,
    )?;
    item.set_item(
        "selected_observation_index",
        result.selected_observation_index,
    )?;
    item.set_item(
        "surrogate",
        result
            .surrogate
            .as_ref()
            .map(|model| registry.shared(py, model))
            .transpose()?,
    )?;
    item.set_item(
        "initial_surrogate",
        result
            .initial_surrogate
            .as_ref()
            .map(|model| registry.shared(py, model))
            .transpose()?,
    )?;
    item.set_item(
        "initial_points",
        result
            .initial_points
            .as_ref()
            .map(|rows| rows.to_owned().into_pyarray(py)),
    )?;
    item.set_item("objective_threshold", result.objective_threshold)?;
    item.set_item("constraint_tolerance", result.constraint_tolerance)?;
    item.set_item("training_sample_count", result.training_sample_count)?;
    item.set_item("final_reevaluated", result.final_reevaluated)?;
    item.set_item("model_fits", result.model_fits)?;
    item.set_item("acquisition_rows", result.acquisition_rows)?;
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    Ok(item)
}

/// One request of an acquisition optimizer generator.
enum AcquisitionRequest {
    /// A design whose negative acquisition the generator asks for.
    Acquisition(Array1<f64>),
    /// A design whose constraint residuals the generator asks for.
    Constraints(Array1<f64>),
}

/// Read one yielded request: a design vector, or `("constraints", design)`; each design is finite with `width` entries.
fn acquisition_request(value: &Bound<'_, PyAny>, width: usize) -> PyResult<AcquisitionRequest> {
    let checked = |design: Array1<f64>| -> PyResult<Array1<f64>> {
        if design.len() != width || design.iter().any(|entry| !entry.is_finite()) {
            return Err(PyValueError::new_err(
                "acquisition optimizer requests need finite design vectors of the problem width",
            ));
        }
        Ok(design)
    };
    if let Ok(pair) = value.cast::<PyTuple>()
        && pair.len() == 2
        && pair.get_item(0)?.extract::<String>().ok().as_deref() == Some("constraints")
    {
        return Ok(AcquisitionRequest::Constraints(checked(
            pair.get_item(1)?.extract::<RealArray1>()?.0,
        )?));
    }
    Ok(AcquisitionRequest::Acquisition(checked(
        value.extract::<RealArray1>()?.0,
    )?))
}

/// Read the final value of an acquisition optimizer: a design vector or an output dictionary.
///
/// A dictionary needs `design` and may hold `negative_acquisition`, `converged`, `termination`,
/// `iterations`, and `acquisition_evaluations` (None means not reported). A value that is neither a
/// dictionary nor a real array raises `TypeError("acquisition_optimizer must return a design vector or an
/// AcquisitionOptimizerOutput.")`; a design that is not one finite vector of the problem width raises
/// `ValueError("acquisition_optimizer must return one finite design vector")`. The native solver checks
/// the evidence fields and clips the design to the box.
fn optimizer_output(
    value: &Bound<'_, PyAny>,
    width: usize,
) -> PyResult<AcquisitionOptimizerOutput> {
    use super::scalars::checked_extract as value_of;
    let design = |candidate: &Bound<'_, PyAny>| -> PyResult<Array1<f64>> {
        let array = candidate.extract::<RealArrayDyn>().map_err(|_| {
            PyTypeError::new_err(
                "acquisition_optimizer must return a design vector or an AcquisitionOptimizerOutput.",
            )
        })?;
        if array.0.ndim() != 1
            || array.0.len() != width
            || array.0.iter().any(|entry| !entry.is_finite())
        {
            return Err(PyValueError::new_err(
                "acquisition_optimizer must return one finite design vector",
            ));
        }
        Ok(Array1::from_iter(array.0.iter().copied()))
    };
    let Ok(record) = value.cast::<PyDict>() else {
        return Ok(AcquisitionOptimizerOutput::design_only(design(value)?));
    };
    let mut output = AcquisitionOptimizerOutput::design_only(design(
        &record
            .get_item("design")?
            .ok_or_else(|| PyValueError::new_err("acquisition optimizer output needs design"))?,
    )?);
    for (key, entry) in record {
        let name: String = key.extract()?;
        match name.as_str() {
            "design" => {}
            "negative_acquisition" => output.negative_acquisition = value_of(&entry)?,
            "converged" => output.converged = value_of(&entry)?,
            "termination" => output.termination = value_of(&entry)?,
            "iterations" => output.iterations = value_of(&entry)?,
            "acquisition_evaluations" => output.acquisition_evaluations = value_of(&entry)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown acquisition optimizer output key: {name}"
                )));
            }
        }
    }
    Ok(output)
}

/// Serve the requests of an acquisition optimizer generator and return its final value.
///
/// A direct return (an object without `send`) is the final value. A generator yields design vectors and
/// receives the negative acquisition, or yields `("constraints", design)` and receives `ConstraintResiduals`
/// (only when the problem has constraints). Native errors, for example a budget denial of a direct query,
/// close the generator and propagate; the native solver then ends the run as for its own search.
fn serve_acquisition_requests<'py>(
    py: Python<'py>,
    request: Bound<'py, PyAny>,
    problem: &mut AcquisitionProblem<'_>,
    errors: &RefCell<Option<PyErr>>,
) -> Result<Bound<'py, PyAny>> {
    let is_generator = match request.hasattr("send") {
        Ok(value) => value,
        Err(error) => return callback_failure(errors, error),
    };
    if !is_generator {
        return Ok(request);
    }
    let width = problem.start.len();
    let close = |native: DesignOptError| -> Result<Bound<'py, PyAny>> {
        if let Err(cleanup) = request.call_method0("close") {
            let _: Result<()> = callback_failure(errors, cleanup);
        }
        Err(native)
    };
    let mut next = request.call_method1("send", (py.None(),));
    loop {
        let value = match next {
            Ok(value) => value,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                return match error.value(py).getattr("value") {
                    Ok(value) => Ok(value),
                    Err(error) => callback_failure(errors, error),
                };
            }
            Err(error) => return callback_failure(errors, error),
        };
        let parsed = match acquisition_request(&value, width) {
            Ok(parsed) => parsed,
            Err(error) => {
                let _: Result<()> = callback_failure(errors, error);
                return close(DesignOptError::Evaluation(
                    "invalid acquisition optimizer request".into(),
                ));
            }
        };
        next = match parsed {
            AcquisitionRequest::Acquisition(design) => {
                match (problem.negative_acquisition)(design.view()) {
                    Ok(score) => request.call_method1("send", (score,)),
                    Err(native) => return close(native),
                }
            }
            AcquisitionRequest::Constraints(design) => {
                let Some(constraints) = problem.constraints.as_mut() else {
                    return close(DesignOptError::Evaluation(
                        "the acquisition problem has no constraints to request".into(),
                    ));
                };
                match constraints(design.view()) {
                    Ok(residuals) => Py::new(py, PyConstraintResiduals { inner: residuals })
                        .and_then(|record| request.call_method1("send", (record,))),
                    Err(native) => return close(native),
                }
            }
        };
    }
}

/// Minimize an expensive objective on a finite DesignBox with native Gaussian-process Bayesian optimization.
///
/// Behavior: the solver evaluates `initial_design` (zero or more rows, at most `initial_evaluations`) plus
/// sampled rows. Each iteration then samples `trial_batch_size` starts, minimizes the negative acquisition
/// from each start, and evaluates the best new candidates, until `max_iterations`, the objective threshold,
/// the budget, or the stop callback ends the run. It returns the best feasible observation, or the
/// observation minimum when none is feasible. `options` are the `BayesianOptions` keys (no
/// `evaluation_ledger`; `max_evaluations` caps every objective and constraint row of the run).
///
/// The objective returns one finite scalar (one value per row with `vectorized=True`). `constraints`
/// returns `ConstraintResiduals`; the residuals must be finite, so `nonfinite_policy="reject"` raises
/// ValueError. Collaborators, all optional:
/// - `sampling_function(lower, upper, count, seed, phase) -> rows`: `count` finite rows inside the box;
///   `phase` is "initial" or "trial"; `seed` is a drawn native integer.
/// - `acquisition_function`: None or "expected_improvement" (default), "probability_of_improvement", or a
///   callable `(points, model, current_best, exploration) -> scores` with one finite nonnegative score per
///   row (larger is preferred). `model` is the `model_trainer` object, or a `BayesianSurrogate` of a native fit.
///   Without `model_trainer`, the native fit runs, also with `warm_start_hyperparameters`.
/// - `acquisition_optimizer(start, bounds, constraint_tolerances) -> design | output`: returns directly, or
///   is a generator that yields design vectors and receives the negative acquisition, and yields
///   `("constraints", design)` and receives `ConstraintResiduals`. Each direct constraint request reserves
///   one constraint row of the budget (none in surrogate-constraint mode). The final value is a design vector
///   or an `AcquisitionOptimizerOutput` dictionary. Default: the native SQP search, the analog of SciPy SLSQP.
/// - `exploration_update(initial, current, iteration) -> offset`: called from iteration 2 (default: halving).
/// - `model_trainer(points, values, options, context) -> model`: called once per model fit with the newest
///   `max_training_samples` rows; `options` is the effective `BayesianOptions` dictionary. `context` is
///   `{"response": {"kind", "column"}, "previous"}`: `kind` is "objective", "inequality", or "equality",
///   `column` the zero-based constraint column (None for the objective), and `previous` the object that the
///   trainer returned at the previous fit of the same response when `warm_start_hyperparameters` is True
///   (None at the first fit of each response, and always None without the option). The model needs a
///   callable `predict(points, *, uncertainty_kind)` that returns `mean` and `standard_deviation` (a
///   dictionary or an object), or is a `BayesianSurrogate`. Default: the native Gaussian-process fit;
///   `fit_bayesian_model(points, values, options, previous=context["previous"])` reproduces it exactly.
/// - `stop_callback(record) -> bool`: True stops the run with status "stopped".
///
/// Result: `success` needs a feasible objective-threshold stop; `useful_completion` also accepts a finite
/// feasible incumbent at the iteration limit. The statuses "max_model_fits" and "max_acquisition_rows" report a
/// surrogate work budget, independent of `max_evaluations`; neither is a success or a useful completion.
/// Actual residuals decide feasibility; surrogate predictions
/// never certify it. The first Python exception propagates unchanged. Native seeds do not reproduce NumPy.
#[pyfunction(signature = (objective, bounds, *, initial_design=None, options=None, seed=0, vectorized=false, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, sampling_function=None, acquisition_function=None, acquisition_optimizer=None, exploration_update=None, model_trainer=None, stop_callback=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the problem, the controls, and six independent collaborators as keywords."
)]
fn bayesian_optimization<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial_design: Option<RealArray2>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    vectorized: bool,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    sampling_function: Option<Bound<'py, PyAny>>,
    acquisition_function: Option<Bound<'py, PyAny>>,
    acquisition_optimizer: Option<Bound<'py, PyAny>>,
    exploration_update: Option<Bound<'py, PyAny>>,
    model_trainer: Option<Bound<'py, PyAny>>,
    stop_callback: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = bayesian_options(options)?;
    let custom_acquisition = match acquisition_function.as_ref() {
        None => None,
        Some(value) if value.is_callable() => Some(value.clone()),
        Some(value) => {
            let name: String = value.extract()?;
            if !matches!(
                name.as_str(),
                "expected_improvement" | "probability_of_improvement"
            ) {
                return Err(PyValueError::new_err(format!(
                    "acquisition_function must be expected_improvement, probability_of_improvement, or a callable, not {name}"
                )));
            }
            None
        }
    };
    let probability = acquisition_function
        .as_ref()
        .and_then(|value| value.extract::<String>().ok())
        .is_some_and(|name| name == "probability_of_improvement");
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "residual tolerances require constraints",
        ));
    }
    let errors = Rc::new(RefCell::new(None));
    let registry = RefCell::new(ModelRegistry {
        errors: Rc::clone(&errors),
        ..ModelRegistry::default()
    });
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints
        .as_ref()
        .map(|callable| super::point::PythonConstraints {
            py,
            callable,
            errors: &errors,
            vectorized,
        });
    let mut nonlinear = residuals
        .as_mut()
        .map(|residuals| {
            super::constrained::apply_nonfinite_policy(
                NonlinearConstraints::with_optional_tolerances(
                    residuals,
                    inequality_tolerances.map(|array| array.0),
                    equality_tolerances.map(|array| array.0),
                )
                .map_err(native_error)?,
                nonfinite_policy,
            )
        })
        .transpose()?;
    let mut problem = PopulationProblem::new(&mut scalar, &bounds.inner);
    problem.constraints = nonlinear.as_mut();

    // Sampler: (lower, upper, count, seed, phase) -> (count, dimension) rows inside the box.
    let mut sampler =
        |box_: &DesignBox, count: usize, rng: &mut dyn RngCore, phase: SamplingPhase| {
            let reply = sampling_function
                .as_ref()
                .expect("sampler supplied")
                .call1((
                    box_.lower().to_owned().into_pyarray(py),
                    box_.upper().to_owned().into_pyarray(py),
                    count,
                    rng.next_u64(),
                    phase.as_str(),
                ))
                .and_then(|value| value.extract::<RealArray2>());
            match reply {
                Ok(rows) => Ok(rows.0),
                Err(error) => callback_failure(&errors, error),
            }
        };
    // Trainer: (points, values, options, context) -> model. The returned object is registered, so the
    // records and the next fit context give the caller's own object back; a returned BayesianSurrogate
    // keeps its native model for predictions.
    let mut trainer = |points: ArrayView2<'_, f64>,
                       values: ArrayView1<'_, f64>,
                       run: &BayesianOptions,
                       context: &BayesianFitContext<'_>| {
        let reply = (|| {
            let record = options_to_python(py, run)?;
            let item = fit_context_to_python(py, context, &registry.borrow())?;
            model_trainer
                .as_ref()
                .expect("model trainer supplied")
                .call1((
                    points.to_owned().into_pyarray(py),
                    values.to_owned().into_pyarray(py),
                    record,
                    item,
                ))
        })();
        let object = match reply {
            Ok(object) => object,
            Err(error) => return callback_failure(&errors, error),
        };
        let native = object
            .extract::<PyRef<'_, PyBayesianSurrogate>>()
            .ok()
            .map(|surrogate| Rc::clone(&surrogate.model));
        let has_predict = native.is_some()
            || object
                .getattr("predict")
                .map(|method| method.is_callable())
                .unwrap_or(false);
        if !has_predict {
            return callback_failure(
                &errors,
                PyTypeError::new_err(
                    "model_trainer must return a model with a callable predict method.",
                ),
            );
        }
        let model = Rc::new(PythonSurrogate {
            model: object.unbind(),
            native,
            errors: Rc::clone(&errors),
        });
        registry.borrow_mut().add_python(&model);
        Ok(model as Rc<dyn SurrogateModel>)
    };
    // Custom acquisition: (points, model, current_best, exploration) -> one score per row. The solver
    // passes a shared handle, so Python receives the caller's object or a BayesianSurrogate of the handle.
    let mut scores = |points: ArrayView2<'_, f64>,
                      model: &Rc<dyn SurrogateModel>,
                      current_best: f64,
                      exploration: f64| {
        let object = match registry.borrow().shared(py, model) {
            Ok(object) => object,
            Err(error) => return callback_failure(&errors, error),
        };
        let reply = custom_acquisition
            .as_ref()
            .expect("custom acquisition supplied")
            .call1((
                points.to_owned().into_pyarray(py),
                object,
                current_best,
                exploration,
            ))
            .and_then(|value| value.extract::<RealArrayDyn>())
            .and_then(|value| {
                Ok(
                    super::scalar_or_vector(Some(value), "acquisition_function")?
                        .expect("a supplied value gives a vector"),
                )
            });
        match reply {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    // Acquisition optimizer: a direct reply or a request generator (see `serve_acquisition_requests`).
    let mut optimizer = |search: &mut AcquisitionProblem<'_>| {
        let width = search.start.len();
        let reply = tolerances_to_python(py, search.constraint_tolerances).and_then(|tolerances| {
            acquisition_optimizer
                .as_ref()
                .expect("acquisition optimizer supplied")
                .call1((
                    search.start.to_owned().into_pyarray(py),
                    PyDesignBox {
                        inner: search.bounds.clone(),
                    },
                    tolerances,
                ))
        });
        let request = match reply {
            Ok(request) => request,
            Err(error) => return callback_failure(&errors, error),
        };
        let returned = serve_acquisition_requests(py, request, search, &errors)?;
        match optimizer_output(&returned, width) {
            Ok(output) => Ok(output),
            Err(error) => callback_failure(&errors, error),
        }
    };
    // Exploration: (initial, current, iteration) -> next offset, from iteration 2.
    let mut schedule = |initial: f64, current: f64, iteration: usize| {
        let reply = exploration_update
            .as_ref()
            .expect("exploration update supplied")
            .call1((initial, current, iteration))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value));
        match reply {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    // Stop: (iteration record) -> True stops with "stopped"; a Python error also stops and propagates.
    let mut observer = |record: &BayesianIteration| {
        if errors.borrow().is_some() {
            return true;
        }
        let reply = iteration_to_python(py, record, &registry.borrow())
            .and_then(|item| {
                stop_callback
                    .as_ref()
                    .expect("stop callback supplied")
                    .call1((item,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match reply {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut callbacks = BayesianCallbacks {
        sampling_function: sampling_function
            .as_ref()
            .map(|_| &mut sampler as &mut designopt_point::bayesian::BayesianSampler<'_>),
        acquisition_function: if custom_acquisition.is_some() {
            AcquisitionFunction::Custom(&mut scores)
        } else if probability {
            AcquisitionFunction::ProbabilityOfImprovement
        } else {
            AcquisitionFunction::ExpectedImprovement
        },
        acquisition_optimizer: acquisition_optimizer
            .as_ref()
            .map(|_| &mut optimizer as &mut designopt_point::bayesian::AcquisitionOptimizer<'_>),
        exploration_update: exploration_update
            .as_ref()
            .map(|_| &mut schedule as &mut designopt_point::bayesian::ExplorationUpdate<'_>),
        model_trainer: model_trainer
            .as_ref()
            .map(|_| &mut trainer as &mut designopt_point::bayesian::ModelTrainer<'_>),
        stop_callback: stop_callback
            .as_ref()
            .map(|_| &mut observer as &mut designopt_point::bayesian::BayesianStopCallback<'_>),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        initial_design.as_ref().map(|rows| rows.as_array()),
        &mut rng,
        &settings,
        &mut callbacks,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    result_to_python(py, &result, &registry.borrow())
}

/// Fit one native Gaussian process with the model-fit policy of `bayesian_optimization`.
///
/// Behavior: this is the built-in model fit of `bayesian_optimization`, for the objective and for each
/// constraint column. `points` holds finite training designs, shape (n_samples, n_variables), one design per
/// row. `values` holds one finite response per design and is flattened to (n_samples,). `options` is None or
/// a `BayesianOptions` dictionary; the fit reads the start values `kernel_length_scale`, `signal_variance`,
/// `noise`, and `rational_quadratic_alpha`, the switch `fit_hyperparameters`,
/// `noise_standard_deviation_lower_bound`, `hyperparameter_max_iterations`, and the `kernel` and `basis`
/// families. The caller chooses the rows; the solver passes its training window. `previous` is None or the
/// `BayesianSurrogate` of a native Gaussian process. With `previous` (a warm start), its fitted length scale,
/// signal variance, and noise replace the start values; when both kernels are "rational_quadratic", its
/// fitted shape also replaces the shape start. The result is a new `BayesianSurrogate`.
///
/// A `model_trainer` that returns `fit_bayesian_model(points, values, options, previous=context["previous"])`
/// reproduces the built-in fit exactly, with and without `warm_start_hyperparameters`.
///
/// Theory: the fitted values of `previous` belong to the standardized coordinates of its own training rows,
/// and this fit standardizes with the current rows, so the start lies near, not at, the previous optimum.
/// The likelihood search usually needs fewer evaluations, but it can stay in the basin of the previous
/// optimum, so the model can differ from a fit with the configured starts.
///
/// Errors: `TypeError("previous must be a GaussianProcess or None.")` for a `previous` that is not the
/// `BayesianSurrogate` of a native Gaussian process (for example a caller model); `ValueError` for an
/// unknown option key, invalid options, or invalid training data; `RuntimeError` when the starting covariance
/// is not positive definite.
#[pyfunction(signature = (points, values, options=None, *, previous=None))]
fn fit_bayesian_model(
    points: RealArray2,
    values: RealArrayDyn,
    options: Option<&Bound<'_, PyDict>>,
    previous: Option<Bound<'_, PyAny>>,
) -> PyResult<PyBayesianSurrogate> {
    let settings = bayesian_options(options)?;
    let previous = match previous {
        None => None,
        Some(object) => match object.extract::<PyRef<'_, PyBayesianSurrogate>>() {
            Ok(surrogate) if surrogate.process().is_some() => Some(Rc::clone(&surrogate.model)),
            _ => {
                return Err(PyTypeError::new_err(
                    "previous must be a GaussianProcess or None.",
                ));
            }
        },
    };
    let values = Array1::from_iter(values.0.iter().copied());
    let model = designopt_point::bayesian::fit_bayesian_model(
        points.as_array(),
        values.view(),
        &settings,
        previous.as_deref(),
    )
    .map_err(native_error)?;
    Ok(PyBayesianSurrogate {
        model: Rc::new(model),
    })
}

/// Register the Bayesian workflow, the public built-in fit, and their model classes.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBayesianSurrogate>()?;
    module.add_class::<PyFeasibilityModel>()?;
    module.add_function(wrap_pyfunction!(bayesian_optimization, module)?)?;
    module.add_function(wrap_pyfunction!(fit_bayesian_model, module)?)?;
    Ok(())
}
