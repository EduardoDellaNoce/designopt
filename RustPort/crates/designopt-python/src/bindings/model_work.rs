//! Stateful native composite evaluators with explicit actual-model-row accounting.

use super::regions::to_python;
use super::scalars::checked_extract;
use super::{
    BooleanArray1, PyDesignEvaluation, RealArray1, RealArray2, RealArrayDyn, callback_failure,
    native_error, scalar_or_vector,
};
use designopt_core::{
    DeficitScore, DesignEvaluation, DesignEvaluator, DesignOptError, DistanceMetric, Result,
    StatisticalDistance,
};
use designopt_sso::LabelScorers;
use designopt_sso::evaluation::*;
use designopt_sso::model_work::*;
use ndarray::{Array1, ArrayView1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::{cell::RefCell, rc::Rc};

type ErrorSlot = Rc<RefCell<Option<PyErr>>>;

/// Immutable native prediction trust and retained training schema.
/// A missing training-data box means no training row satisfied every requirement.
#[pyclass(name = "PredictionRange", frozen, module = "designopt_rust")]
struct PyPredictionRange {
    inner: PredictionRange,
}
#[pymethods]
impl PyPredictionRange {
    /// Construct inclusive trust bounds with matching positive widths and no NaN.
    /// Infinity permits extrapolation along a coordinate. Reversed bounds define an empty range.
    #[staticmethod]
    fn from_bounds(lower: RealArray1, upper: RealArray1) -> PyResult<Self> {
        Ok(Self {
            inner: PredictionRange::from_bounds(lower.0, upper.0).map_err(native_error)?,
        })
    }

    /// Return the concrete native trust-policy name.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            PredictionRange::Unrestricted => "unrestricted",
            PredictionRange::TrainingBox(_) => "training_box",
            PredictionRange::TrustedBox { .. } => "trusted_box",
            PredictionRange::TrainingData { .. } => "training_data",
            PredictionRange::RejectAll => "reject_all",
        }
    }
    /// Return copied finite ordered trust bounds, or None when no DesignBox represents this policy.
    /// Infinite or reversed explicit endpoints remain available through lower and upper.
    #[getter]
    fn bounds(&self) -> Option<super::PyDesignBox> {
        match &self.inner {
            PredictionRange::TrainingBox(inner) => Some(super::PyDesignBox {
                inner: inner.clone(),
            }),
            PredictionRange::TrustedBox { lower, upper } => {
                designopt_core::DesignBox::new(lower.clone(), upper.clone())
                    .ok()
                    .map(|inner| super::PyDesignBox { inner })
            }
            PredictionRange::TrainingData { bounds, .. } => {
                bounds.as_ref().map(|inner| super::PyDesignBox {
                    inner: inner.clone(),
                })
            }
            _ => None,
        }
    }
    /// Return copied lower trust endpoints, or None when this policy has no retained bounds.
    /// Explicit trusted endpoints can be infinite or form a reversed empty interval.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray1<f64>>> {
        let lower = match &self.inner {
            PredictionRange::TrainingBox(bounds) => Some(bounds.lower()),
            PredictionRange::TrustedBox { lower, .. } => Some(lower),
            PredictionRange::TrainingData { bounds, .. } => {
                bounds.as_ref().map(|value| value.lower())
            }
            _ => None,
        };
        lower.map(|values| values.to_owned().into_pyarray(py))
    }

    /// Return copied upper trust endpoints, or None when this policy has no retained bounds.
    /// Explicit trusted endpoints can be infinite or form a reversed empty interval.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray1<f64>>> {
        let upper = match &self.inner {
            PredictionRange::TrainingBox(bounds) => Some(bounds.upper()),
            PredictionRange::TrustedBox { upper, .. } => Some(upper),
            PredictionRange::TrainingData { bounds, .. } => {
                bounds.as_ref().map(|value| value.upper())
            }
            _ => None,
        };
        upper.map(|values| values.to_owned().into_pyarray(py))
    }

    /// Return the declared design width for training evidence or a supplied box, otherwise None.
    #[getter]
    fn design_dimension(&self) -> Option<usize> {
        match &self.inner {
            PredictionRange::TrainingData {
                design_dimension, ..
            } => Some(*design_dimension),
            PredictionRange::TrainingBox(bounds) => Some(bounds.dimension()),
            PredictionRange::TrustedBox { lower, .. } => Some(lower.len()),
            _ => None,
        }
    }
    /// Return the retained trained-response width, or None for a trust policy without training-response evidence.
    #[getter]
    fn response_width(&self) -> Option<usize> {
        self.inner.response_width()
    }
}

/// Read an actual-leaf-row cap. None disables the cap; rejected batches do not change native counters.
pub(super) fn work_policy(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ModelWorkPolicy> {
    let mut policy = ModelWorkPolicy::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "maximum_rows" => policy.maximum_rows = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown model-work option: {name}"
                    )));
                }
            }
        }
    }
    Ok(policy)
}

/// Invoke an ordinary Python leaf model with owned input and preserve its original exception.
struct PythonLeaf {
    callback: Py<PyAny>,
    errors: ErrorSlot,
}
impl DesignEvaluator for PythonLeaf {
    /// Copy sample-major finite rows into Python and copy the returned checked deficit record.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        Python::attach(|py| {
            match self
                .callback
                .bind(py)
                .call1((samples.to_owned().into_pyarray(py),))
                .and_then(|value| {
                    Ok(value
                        .extract::<PyRef<'_, PyDesignEvaluation>>()?
                        .inner
                        .clone())
                }) {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&self.errors, error),
            }
        })
    }
}

/// Keep a design-aware multi-fidelity selection callback and its original error evidence.
struct PythonDecision {
    callback: Py<PyAny>,
    errors: ErrorSlot,
}
impl FidelityDecision for PythonDecision {
    /// Return strict Boolean selection for each row from copied designs and an independent deficit record.
    fn select(
        &mut self,
        samples: ArrayView2<'_, f64>,
        low: &DesignEvaluation,
    ) -> Result<Array1<bool>> {
        Python::attach(|py| {
            match self
                .callback
                .bind(py)
                .call1((
                    samples.to_owned().into_pyarray(py),
                    PyDesignEvaluation { inner: low.clone() },
                ))
                .and_then(|value| Ok(value.extract::<BooleanArray1>()?.0))
            {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&self.errors, error),
            }
        })
    }
}

/// Adapt one vectorized score callback without changing authoritative native satisfaction labels.
pub(super) struct PythonScore {
    pub(super) callback: Py<PyAny>,
    pub(super) errors: ErrorSlot,
}
impl DeficitScore for PythonScore {
    /// Pass owned selected deficits and expanded positive weights; copy one returned real score per row.
    fn score(
        &mut self,
        deficits: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>> {
        Python::attach(|py| {
            match self
                .callback
                .bind(py)
                .call1((
                    deficits.to_owned().into_pyarray(py),
                    weights.to_owned().into_pyarray(py),
                ))
                .and_then(|value| Ok(value.extract::<RealArray1>()?.0))
            {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&self.errors, error),
            }
        })
    }
}

/// Adapt a mutable A-coordinate distance callback with strict scalar result validation.
struct PythonDistance {
    callback: Py<PyAny>,
    errors: ErrorSlot,
}
impl CompensationDistance for PythonDistance {
    /// Pass two independent finite vectors and return the original real scalar distance.
    fn distance(&mut self, first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Result<f64> {
        Python::attach(|py| {
            match self
                .callback
                .bind(py)
                .call1((
                    first.to_owned().into_pyarray(py),
                    second.to_owned().into_pyarray(py),
                ))
                .and_then(|value| checked_extract::<f64>(&value))
            {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&self.errors, error),
            }
        })
    }
}

/// Own independent score and distance hooks for one compensation evaluator.
#[derive(Default)]
struct CallbackSet {
    performance_good: Option<PythonScore>,
    performance_bad: Option<PythonScore>,
    physical_good: Option<PythonScore>,
    physical_bad: Option<PythonScore>,
    distance: Option<PythonDistance>,
}
impl CallbackSet {
    /// Borrow callback trait objects without Send, Sync, global state, or retained Python array views.
    fn native(&mut self) -> CompensationCallbacks<'_> {
        CompensationCallbacks {
            scorers: LabelScorers {
                performance_good: self
                    .performance_good
                    .as_mut()
                    .map(|value| value as &mut dyn DeficitScore),
                performance_bad: self
                    .performance_bad
                    .as_mut()
                    .map(|value| value as &mut dyn DeficitScore),
                physical_good: self
                    .physical_good
                    .as_mut()
                    .map(|value| value as &mut dyn DeficitScore),
                physical_bad: self
                    .physical_bad
                    .as_mut()
                    .map(|value| value as &mut dyn DeficitScore),
            },
            distance: self
                .distance
                .as_mut()
                .map(|value| value as &mut dyn CompensationDistance),
        }
    }
}

/// Share one stateful native child inside an acyclic composite graph on the creating Python thread.
#[derive(Clone)]
pub(super) struct SharedEvaluator(Rc<RefCell<Node>>);
impl WorkEvaluator for SharedEvaluator {
    /// Forward the same context through children; only native leaf adapters admit actual model rows.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        self.0
            .try_borrow_mut()
            .map_err(|_| {
                DesignOptError::Evaluation(
                    "a native evaluator cannot recursively evaluate itself".into(),
                )
            })?
            .evaluate_with_context(samples, context, channel)
    }
}

/// Own one heap-stored evaluator while shared child handles retain graph state.
enum Node {
    Prediction {
        evaluator: Box<LeafEvaluator<FastForwardEvaluator<'static>>>,
        errors: ErrorSlot,
    },
    Leaf {
        evaluator: Box<LeafEvaluator<PythonLeaf>>,
        errors: ErrorSlot,
    },
    Multi {
        evaluator: Box<MultiFidelityEvaluator<SharedEvaluator, SharedEvaluator, PythonDecision>>,
        low: SharedEvaluator,
        high: SharedEvaluator,
        errors: ErrorSlot,
    },
    Compensation {
        evaluator: Box<CompensationEvaluator<SharedEvaluator>>,
        base: SharedEvaluator,
        callbacks: CallbackSet,
        errors: ErrorSlot,
    },
    CoordinateCompensation {
        evaluator: Box<CompensationEvaluator<SharedEvaluator, CoordinateCompensationOptimizer>>,
        base: SharedEvaluator,
        callbacks: CallbackSet,
        errors: ErrorSlot,
    },
}
impl WorkEvaluator for Node {
    /// Execute the concrete native adapter and pass the unchanged accounting context to nested children.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        match self {
            Self::Prediction { evaluator, .. } => {
                evaluator.evaluate_with_context(samples, context, channel)
            }
            Self::Leaf { evaluator, .. } => {
                evaluator.evaluate_with_context(samples, context, channel)
            }
            Self::Multi { evaluator, .. } => {
                evaluator.evaluate_with_context(samples, context, channel)
            }
            Self::Compensation {
                evaluator,
                callbacks,
                ..
            } => evaluator.evaluate_with_callbacks(samples, context, &mut callbacks.native()),
            Self::CoordinateCompensation {
                evaluator,
                callbacks,
                ..
            } => evaluator.evaluate_with_callbacks(samples, context, &mut callbacks.native()),
        }
    }
}
impl SharedEvaluator {
    /// Recover the first original Python callback exception after native borrows have ended.
    pub(super) fn take_error(&self) -> Option<PyErr> {
        let node = self.0.try_borrow().ok()?;
        match &*node {
            Node::Leaf { errors, .. } | Node::Prediction { errors, .. } => {
                errors.borrow_mut().take()
            }
            Node::Multi {
                errors, low, high, ..
            } => errors
                .borrow_mut()
                .take()
                .or_else(|| low.take_error())
                .or_else(|| high.take_error()),
            Node::Compensation { errors, base, .. }
            | Node::CoordinateCompensation { errors, base, .. } => {
                errors.borrow_mut().take().or_else(|| base.take_error())
            }
        }
    }

    /// Return latest native adapter evidence, preserving absence before an evaluation and for plain leaves.
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let node = self
            .0
            .try_borrow()
            .map_err(|_| PyRuntimeError::new_err("evaluator diagnostics are busy"))?;
        match &*node {
            Node::Leaf { .. } => Ok(None),
            Node::Prediction { evaluator, .. } => evaluator
                .inner()
                .diagnostics()
                .map(|value| to_python(py, value))
                .transpose(),
            Node::Multi { evaluator, .. } => evaluator
                .diagnostics()
                .map(|value| {
                    let output = to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?;
                    output.set_item(
                        "low_evaluation",
                        value
                            .low_evaluation
                            .as_ref()
                            .map(|value| PyDesignEvaluation {
                                inner: value.clone(),
                            }),
                    )?;
                    output.set_item(
                        "high_evaluation",
                        value
                            .high_evaluation
                            .as_ref()
                            .map(|value| PyDesignEvaluation {
                                inner: value.clone(),
                            }),
                    )?;
                    Ok(output.into_any().unbind())
                })
                .transpose(),
            Node::Compensation { evaluator, .. } => evaluator
                .diagnostics()
                .map(|value| compensation_diagnostics(py, value))
                .transpose(),
            Node::CoordinateCompensation { evaluator, .. } => evaluator
                .diagnostics()
                .map(|value| compensation_diagnostics(py, value))
                .transpose(),
        }
    }
}

/// Copy native compensation diagnostics and expose selected deficit records through their checked Python class.
fn compensation_diagnostics(
    py: Python<'_>,
    value: &CompensationDiagnostics,
) -> PyResult<Py<PyAny>> {
    let output = to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?;
    let samples = PyList::empty(py);
    for row in &value.samples {
        let item = to_python(py, row)?.into_bound(py).cast_into::<PyDict>()?;
        item.set_item(
            "selected_evaluation",
            row.selected_evaluation
                .as_ref()
                .map(|value| PyDesignEvaluation {
                    inner: value.clone(),
                }),
        )?;
        samples.append(item)?;
    }
    output.set_item("samples", samples)?;
    Ok(output.into_any().unbind())
}

/// Copy partial actual-model evidence without inventing deficits for missing input rows.
pub(super) fn partial_to_python<'py>(
    py: Python<'py>,
    frames: &[PartialEvaluation],
) -> PyResult<Bound<'py, PyList>> {
    let output = PyList::empty(py);
    for frame in frames {
        let item = to_python(py, frame)?.into_bound(py).cast_into::<PyDict>()?;
        item.set_item(
            "evaluation",
            PyDesignEvaluation {
                inner: frame.evaluation.clone(),
            },
        )?;
        output.append(item)?;
    }
    Ok(output)
}

/// Own stateful native leaf or composite evaluators without cross-thread callback requirements.
/// Children share native state. Compensation can retain bounded warm-start caches across calls.
/// evaluate() returns actual-row counts and ordinary work-limit evidence. __call__ returns only checked deficits.
#[pyclass(name = "NativeEvaluator", unsendable, module = "designopt_rust")]
pub(super) struct PyNativeEvaluator {
    inner: SharedEvaluator,
}
impl PyNativeEvaluator {
    /// Borrow a stateful evaluator handle for native contextual optimization without charging logical dispatch rows.
    pub(super) fn shared(&self) -> SharedEvaluator {
        self.inner.clone()
    }
}
#[pymethods]
impl PyNativeEvaluator {
    /// Predict response measures through native deficit conversion and explicit design-domain trust.
    /// Omitted predictors repeat supplied deficit defaults; omitted defaults declare zero requirements.
    /// Prediction trust is unrestricted by default. A supplied box rejects outside rows using positive infinity.
    #[staticmethod]
    #[pyo3(signature = (performance=None, physical=None, *, performance_default=None, physical_default=None, performance_conversion=None, physical_conversion=None, performance_range=None, physical_range=None, retain_diagnostics=false))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Each response group has independent prediction, conversion, and trust inputs."
    )]
    fn prediction(
        performance: Option<Py<PyAny>>,
        physical: Option<Py<PyAny>>,
        performance_default: Option<RealArray1>,
        physical_default: Option<RealArray1>,
        performance_conversion: Option<&Bound<'_, PyDict>>,
        physical_conversion: Option<&Bound<'_, PyDict>>,
        performance_range: Option<&Bound<'_, PyAny>>,
        physical_range: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = checked_extract)] retain_diagnostics: bool,
    ) -> PyResult<Self> {
        let errors = ErrorSlot::default();
        let performance = prediction_group(
            performance,
            performance_default,
            performance_conversion,
            performance_range,
            &errors,
        )?;
        let physical = prediction_group(
            physical,
            physical_default,
            physical_conversion,
            physical_range,
            &errors,
        )?;
        let mut evaluator = FastForwardEvaluator::new(performance, physical);
        evaluator.set_diagnostics(retain_diagnostics);
        Ok(Self {
            inner: SharedEvaluator(Rc::new(RefCell::new(Node::Prediction {
                evaluator: Box::new(LeafEvaluator::new(evaluator)),
                errors,
            }))),
        })
    }

    /// Mark an ordinary Python callable as an actual-model leaf. Its owned batch determines admitted row counts.
    #[staticmethod]
    fn leaf(callback: Py<PyAny>) -> Self {
        let errors = ErrorSlot::default();
        Self {
            inner: SharedEvaluator(Rc::new(RefCell::new(Node::Leaf {
                evaluator: Box::new(LeafEvaluator::new(PythonLeaf {
                    callback,
                    errors: errors.clone(),
                })),
                errors,
            }))),
        }
    }

    /// Combine native children with a design-aware Boolean decision and explicit physical-fidelity policy.
    /// verify_all checks every physical row with high fidelity. trust_low_fidelity can change physical labels.
    /// Low-model rejection forces detailed replacement. Per-call model_work limits actual nested leaf rows.
    #[staticmethod]
    #[pyo3(signature = (low, high, decision, *, physical_policy="verify_all", model_work=None, retain_evaluations=false))]
    fn multi_fidelity(
        low: &Self,
        high: &Self,
        decision: Py<PyAny>,
        physical_policy: &str,
        model_work: Option<&Bound<'_, PyDict>>,
        #[pyo3(from_py_with = checked_extract)] retain_evaluations: bool,
    ) -> PyResult<Self> {
        let errors = ErrorSlot::default();
        let mut evaluator = MultiFidelityEvaluator::new(
            low.shared(),
            high.shared(),
            PythonDecision {
                callback: decision,
                errors: errors.clone(),
            },
        );
        evaluator.set_physical_policy(match physical_policy {
            "verify_all" => PhysicalFidelityPolicy::VerifyAll,
            "trust_low_fidelity" => PhysicalFidelityPolicy::TrustLowFidelity,
            _ => {
                return Err(PyValueError::new_err(
                    "physical_policy must be verify_all or trust_low_fidelity",
                ));
            }
        });
        evaluator.set_model_work(work_policy(model_work)?);
        evaluator.set_retain_evaluations(retain_evaluations);
        Ok(Self {
            inner: SharedEvaluator(Rc::new(RefCell::new(Node::Multi {
                evaluator: Box::new(evaluator),
                low: low.shared(),
                high: high.shared(),
                errors,
            }))),
        })
    }

    /// Search bounded B coordinates for each fixed A row with a native sequential or coordinate optimizer.
    /// Boolean a_mask selects A coordinates. Bounds cover B coordinates or the full design.
    /// The default native sequential quadratic solver can follow different trajectories from SciPy SLSQP.
    /// Custom scorers change ranking only. Custom distance receives copied A vectors and returns a real scalar.
    #[staticmethod]
    #[pyo3(signature = (base, a_mask, lower, upper, *, options=None, optimizer="sequential", precomputed_designs=None, distance=None, scorers=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Independent Python keywords expose model, partition, solver, and hooks."
    )]
    fn compensation(
        base: &Self,
        a_mask: BooleanArray1,
        lower: RealArray1,
        upper: RealArray1,
        options: Option<&Bound<'_, PyDict>>,
        optimizer: &str,
        precomputed_designs: Option<RealArray2>,
        distance: Option<Py<PyAny>>,
        scorers: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let space =
            CompensationSpace::new(a_mask.0.to_vec(), lower.0, upper.0).map_err(native_error)?;
        let options = compensation_options(options)?;
        let errors = ErrorSlot::default();
        let mut callbacks = CallbackSet {
            distance: distance.map(|callback| PythonDistance {
                callback,
                errors: errors.clone(),
            }),
            ..CallbackSet::default()
        };
        if let Some(scorers) = scorers {
            for (key, value) in scorers {
                let callback = if value.is_none() {
                    None
                } else {
                    Some(PythonScore {
                        callback: value.unbind(),
                        errors: errors.clone(),
                    })
                };
                match key.extract::<String>()?.as_str() {
                    "performance_good" => callbacks.performance_good = callback,
                    "performance_bad" => callbacks.performance_bad = callback,
                    "physical_good" => callbacks.physical_good = callback,
                    "physical_bad" => callbacks.physical_bad = callback,
                    name => {
                        return Err(PyValueError::new_err(format!(
                            "unknown scorer callback: {name}"
                        )));
                    }
                }
            }
        }
        let node = match optimizer {
            "sequential" => {
                let mut evaluator = CompensationEvaluator::new(base.shared(), space, options)
                    .map_err(native_error)?;
                if let Some(samples) = precomputed_designs {
                    evaluator
                        .set_precomputed_designs(samples.as_array())
                        .map_err(native_error)?;
                }
                Node::Compensation {
                    evaluator: Box::new(evaluator),
                    base: base.shared(),
                    callbacks,
                    errors,
                }
            }
            "coordinate" => {
                let mut evaluator = CompensationEvaluator::with_optimizer(
                    base.shared(),
                    space,
                    options,
                    CoordinateCompensationOptimizer,
                )
                .map_err(native_error)?;
                if let Some(samples) = precomputed_designs {
                    evaluator
                        .set_precomputed_designs(samples.as_array())
                        .map_err(native_error)?;
                }
                Node::CoordinateCompensation {
                    evaluator: Box::new(evaluator),
                    base: base.shared(),
                    callbacks,
                    errors,
                }
            }
            _ => {
                return Err(PyValueError::new_err(
                    "optimizer must be sequential or coordinate",
                ));
            }
        };
        Ok(Self {
            inner: SharedEvaluator(Rc::new(RefCell::new(node))),
        })
    }

    /// Evaluate finite sample-major rows with a fresh outer actual-model-row cap.
    /// Return evaluation or None, actual work counts, termination, work_limit, partial_evaluation, and latest diagnostics.
    /// A cap rejects a complete leaf batch before invocation. Original Python callback exceptions propagate unchanged.
    #[pyo3(signature = (samples, *, model_work=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
        model_work: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let operation = evaluate_with_work(
            &mut self.shared(),
            samples.as_array(),
            work_policy(model_work)?,
        );
        if let Some(error) = self.inner.take_error() {
            return Err(error);
        }
        let output = PyDict::new(py);
        output.set_item("model_work", to_python(py, &operation.model_work)?)?;
        output.set_item("diagnostics", self.inner.diagnostics(py)?)?;
        match operation.result {
            Ok(evaluation) => {
                output.set_item("evaluation", PyDesignEvaluation { inner: evaluation })?;
                output.set_item("termination", "complete")?;
                output.set_item("work_limit", py.None())?;
                output.set_item("partial_evaluation", PyList::empty(py))?;
            }
            Err(failure) => {
                if let Some(limit) = failure.work_limit() {
                    output.set_item("evaluation", py.None())?;
                    output.set_item("termination", "work_limit")?;
                    output.set_item("work_limit", to_python(py, limit)?)?;
                    output.set_item(
                        "partial_evaluation",
                        partial_to_python(py, &failure.partial_evidence)?,
                    )?;
                } else {
                    return Err(native_error(failure.into_core_error()));
                }
            }
        }
        Ok(output)
    }

    /// Evaluate finite rows and return checked deficits; an ordinary work limit raises RuntimeError with native work_limit evidence.
    fn __call__(&self, py: Python<'_>, samples: RealArray2) -> PyResult<PyDesignEvaluation> {
        let operation = evaluate_with_work(
            &mut self.shared(),
            samples.as_array(),
            ModelWorkPolicy::default(),
        );
        if let Some(error) = self.inner.take_error() {
            return Err(error);
        }
        match operation.result {
            Ok(evaluation) => Ok(PyDesignEvaluation { inner: evaluation }),
            Err(failure) => {
                if let Some(limit) = failure.work_limit() {
                    let error = PyRuntimeError::new_err(limit.to_string());
                    error
                        .value(py)
                        .setattr("work_limit", to_python(py, limit)?)?;
                    error
                        .value(py)
                        .setattr("model_work", to_python(py, &operation.model_work)?)?;
                    error.value(py).setattr(
                        "partial_evaluation",
                        partial_to_python(py, &failure.partial_evidence)?,
                    )?;
                    Err(error)
                } else {
                    Err(native_error(failure.into_core_error()))
                }
            }
        }
    }

    /// Return copied latest adapter diagnostics, or None before the first attempt and for plain leaves.
    #[getter]
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner.diagnostics(py)
    }
}

/// Return native compensation options with independent retention flags and unchanged search defaults.
#[pyfunction]
fn compensation_defaults(py: Python<'_>) -> PyResult<Py<PyAny>> {
    to_python(py, &CompensationOptions::default())
}

/// Register stateful contextual evaluators and their native compensation defaults.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPredictionRange>()?;
    module.add_class::<PyNativeEvaluator>()?;
    module.add_function(wrap_pyfunction!(compensation_defaults, module)?)?;
    module.add_function(wrap_pyfunction!(prediction_range_from_training, module)?)?;
    module.add_function(wrap_pyfunction!(score_threshold_decision, module)?)?;
    Ok(())
}

/// Parse the supplied or pooled native distance policy without implicit statistical fallbacks.
fn distance_policy(value: &Bound<'_, PyAny>) -> PyResult<CompensationDistancePolicy> {
    let dictionary = value.cast::<PyDict>()?;
    if dictionary.len() != 1 {
        return Err(PyValueError::new_err(
            "distance needs exactly supplied or pooled",
        ));
    }
    if let Some(value) = dictionary.get_item("supplied")? {
        let metric = if let Ok(name) = value.extract::<String>() {
            match name.as_str() {
                "euclidean" => DistanceMetric::Euclidean,
                "squared_euclidean" => DistanceMetric::SquaredEuclidean,
                "manhattan" => DistanceMetric::Manhattan,
                "chebyshev" => DistanceMetric::Chebyshev,
                "cosine" => DistanceMetric::Cosine,
                "correlation" => DistanceMetric::Correlation,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "invalid parameter-free metric: {name}"
                    )));
                }
            }
        } else {
            let parameters = value.cast::<PyDict>()?;
            if parameters.len() != 1 {
                return Err(PyValueError::new_err(
                    "parameterized metric needs exactly one tag",
                ));
            }
            let (tag, value) = parameters.iter().next().expect("one metric parameter");
            let named = value.cast::<PyDict>()?;
            if named.len() != 1 {
                return Err(PyValueError::new_err(
                    "parameterized metric needs one named parameter",
                ));
            }
            match tag.extract::<String>()?.as_str() {
                "minkowski" => DistanceMetric::Minkowski {
                    power: checked_extract(
                        &named
                            .get_item("power")?
                            .ok_or_else(|| PyValueError::new_err("missing power"))?,
                    )?,
                },
                "standardized_euclidean" => DistanceMetric::StandardizedEuclidean {
                    variance: named
                        .get_item("variance")?
                        .ok_or_else(|| PyValueError::new_err("missing variance"))?
                        .extract::<RealArray1>()?
                        .0,
                },
                "mahalanobis" => DistanceMetric::Mahalanobis {
                    inverse_covariance: named
                        .get_item("inverse_covariance")?
                        .ok_or_else(|| PyValueError::new_err("missing inverse_covariance"))?
                        .extract::<RealArray2>()?
                        .0,
                },
                _ => return Err(PyValueError::new_err("unsupported parameterized metric")),
            }
        };
        return Ok(CompensationDistancePolicy::Supplied(metric));
    }
    let pooled = dictionary
        .get_item("pooled")?
        .ok_or_else(|| PyValueError::new_err("distance needs supplied or pooled"))?;
    let pooled = pooled.cast::<PyDict>()?;
    let mut metric = StatisticalDistance::StandardizedEuclidean;
    for (key, value) in pooled {
        match key.extract::<String>()?.as_str() {
            "metric" => {
                metric = match value.extract::<String>()?.as_str() {
                    "standardized_euclidean" => StatisticalDistance::StandardizedEuclidean,
                    "mahalanobis" => StatisticalDistance::Mahalanobis,
                    _ => return Err(PyValueError::new_err("invalid pooled distance metric")),
                }
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown pooled distance option: {name}"
                )));
            }
        }
    }
    Ok(CompensationDistancePolicy::Pooled { metric })
}

/// Parse source input order or a bounded native nearest-neighbor traversal policy.
fn path_policy(value: &Bound<'_, PyAny>) -> PyResult<CompensationPathPolicy> {
    if value
        .extract::<String>()
        .is_ok_and(|value| value == "input_order")
    {
        return Ok(CompensationPathPolicy::InputOrder);
    }
    let dictionary = value.cast::<PyDict>()?;
    if dictionary.len() != 1 {
        return Err(PyValueError::new_err("path needs exactly nearest_neighbor"));
    }
    let value = dictionary
        .get_item("nearest_neighbor")?
        .ok_or_else(|| PyValueError::new_err("path needs input_order or nearest_neighbor"))?;
    let dictionary = value.cast::<PyDict>()?;
    let (mut starts, mut maximum_starts, mut normalize) = (Some(1), 256, true);
    for (key, value) in dictionary {
        match key.extract::<String>()?.as_str() {
            "starts" => starts = checked_extract(&value)?,
            "maximum_starts" => maximum_starts = checked_extract(&value)?,
            "normalize" => normalize = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown nearest-neighbor path option: {name}"
                )));
            }
        }
    }
    Ok(CompensationPathPolicy::NearestNeighbor {
        starts,
        maximum_starts,
        normalize,
    })
}

/// Parse CompensationScoring overrides while preserving omitted native choices and strict scalar domains.
fn compensation_scoring(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<CompensationScoring> {
    let mut options = CompensationScoring::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "performance_weights" => {
                    options.performance_weights = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(
                            Some(value.extract::<RealArrayDyn>()?),
                            "performance_weights",
                        )?
                    }
                }
                "physical_weights" => {
                    options.physical_weights = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(
                            Some(value.extract::<RealArrayDyn>()?),
                            "physical_weights",
                        )?
                    }
                }
                "performance_policy" => {
                    options.performance_policy =
                        super::sso::scoring_from_python(value.cast::<PyDict>()?)?
                }
                "physical_policy" => {
                    options.physical_policy =
                        super::sso::scoring_from_python(value.cast::<PyDict>()?)?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown compensation_scoring option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse CompensationSearchOptions overrides while preserving omitted native choices and strict scalar domains.
fn compensation_search(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<CompensationSearchOptions> {
    let mut options = CompensationSearchOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "initial_step_fraction" => options.initial_step_fraction = checked_extract(&value)?,
                "contraction" => options.contraction = checked_extract(&value)?,
                "minimum_step_fraction" => options.minimum_step_fraction = checked_extract(&value)?,
                "maximum_sweeps" => options.maximum_sweeps = checked_extract(&value)?,
                "stop_when_satisfied" => options.stop_when_satisfied = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown compensation_search option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse CompensationRetention overrides while preserving omitted native choices and strict scalar domains.
fn compensation_retention(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<CompensationRetention> {
    let mut options = CompensationRetention::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "path" => options.path = checked_extract(&value)?,
                "designs" => options.designs = checked_extract(&value)?,
                "scores" => options.scores = checked_extract(&value)?,
                "initial_counts" => options.initial_counts = checked_extract(&value)?,
                "searches" => options.searches = checked_extract(&value)?,
                "evaluations" => options.evaluations = checked_extract(&value)?,
                "base_evaluations" => options.base_evaluations = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown compensation_retention option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse CompensationOptions overrides while preserving omitted native choices and strict scalar domains.
fn compensation_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<CompensationOptions> {
    let mut options = CompensationOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "initial_design" => {
                    options.initial_design = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), "initial_design")?
                    }
                }
                "additional_starts" => {
                    options.additional_starts = value
                        .try_iter()?
                        .map(|entry| Ok(entry?.extract::<RealArray1>()?.0))
                        .collect::<PyResult<Vec<_>>>()?
                }
                "use_closest" => options.use_closest = checked_extract(&value)?,
                "use_current" => options.use_current = checked_extract(&value)?,
                "use_given_initial" => options.use_given_initial = checked_extract(&value)?,
                "use_center" => options.use_center = checked_extract(&value)?,
                "use_additional" => options.use_additional = checked_extract(&value)?,
                "do_not_optimize_if_initial_is_valid" => {
                    options.do_not_optimize_if_initial_is_valid = checked_extract(&value)?
                }
                "maximum_optimizations" => options.maximum_optimizations = checked_extract(&value)?,
                "maximum_closest" => options.maximum_closest = checked_extract(&value)?,
                "append_new_closest" => options.append_new_closest = checked_extract(&value)?,
                "include_invalid_in_closest" => {
                    options.include_invalid_in_closest = checked_extract(&value)?
                }
                "maximum_cached_designs" => {
                    options.maximum_cached_designs = checked_extract(&value)?
                }
                "normalize_witness_dimensions" => {
                    options.normalize_witness_dimensions = checked_extract(&value)?
                }
                "noisy_repeats" => options.noisy_repeats = checked_extract(&value)?,
                "accept_full_space_samples" => {
                    options.accept_full_space_samples = checked_extract(&value)?
                }
                "requirement_widths" => options.requirement_widths = checked_extract(&value)?,
                "model_work" => options.model_work = work_policy(Some(value.cast::<PyDict>()?))?,
                "scoring" => options.scoring = compensation_scoring(Some(value.cast::<PyDict>()?))?,
                "selection_policy" => {
                    options.selection_policy = match value.extract::<String>()?.as_str() {
                        "performance_score" => CompensationSelectionPolicy::PerformanceScore,
                        "physical_violation_then_performance" => {
                            CompensationSelectionPolicy::PhysicalViolationThenPerformance
                        }
                        _ => {
                            return Err(PyValueError::new_err(
                                "invalid compensation selection policy",
                            ));
                        }
                    }
                }
                "search" => options.search = compensation_search(Some(value.cast::<PyDict>()?))?,
                "path" => options.path = path_policy(&value)?,
                "distance" => options.distance = distance_policy(&value)?,
                "component_index" => options.component_index = checked_extract(&value)?,
                "retention" => {
                    options.retention = compensation_retention(Some(value.cast::<PyDict>()?))?
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown compensation_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Construct a native prediction group with an owned callback, fixed conversion scales, and explicit trust policy.
fn prediction_group(
    callback: Option<Py<PyAny>>,
    defaults: Option<RealArray1>,
    conversion: Option<&Bound<'_, PyDict>>,
    range: Option<&Bound<'_, PyAny>>,
    errors: &ErrorSlot,
) -> PyResult<PredictionGroup<'static>> {
    let Some(callback) = callback else {
        if conversion.is_some() || range.is_some() {
            return Err(PyValueError::new_err(
                "prediction conversion/range requires a predictor",
            ));
        }
        return PredictionGroup::default_deficit(
            defaults.map_or_else(|| Array1::zeros(0), |value| value.0),
        )
        .map_err(native_error);
    };
    if defaults.is_some() {
        return Err(PyValueError::new_err(
            "choose a predictor or default deficits for each group",
        ));
    }
    let trust = if let Some(range) = range {
        if range.is_instance_of::<PyPredictionRange>() {
            range
                .extract::<PyRef<'_, PyPredictionRange>>()?
                .inner
                .clone()
        } else if range.is_instance_of::<super::PyDesignBox>() {
            PredictionRange::TrainingBox(
                range
                    .extract::<PyRef<'_, super::PyDesignBox>>()?
                    .inner
                    .clone(),
            )
        } else {
            match range.extract::<String>()?.as_str() {
                "unrestricted" => PredictionRange::Unrestricted,
                "reject_all" => PredictionRange::RejectAll,
                _ => {
                    return Err(PyValueError::new_err(
                        "prediction range needs PredictionRange, DesignBox, unrestricted, or reject_all",
                    ));
                }
            }
        }
    } else {
        PredictionRange::Unrestricted
    };
    let errors = errors.clone();
    let predict = move |samples: ArrayView2<'_, f64>| {
        Python::attach(|py| {
            match callback
                .bind(py)
                .call1((samples.to_owned().into_pyarray(py),))
                .and_then(|value| Ok(value.extract::<RealArray2>()?.0))
            {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&errors, error),
            }
        })
    };
    PredictionGroup::new(
        predict,
        super::conversion::policy_from_python(conversion)?,
        trust,
    )
    .map_err(native_error)
}

/// Derive native prediction trust with design/response widths and an optional satisfying training box.
/// Empty-policy rejection retains the schema and None bounds. It does not discard trained-response evidence.
#[pyfunction(signature = (samples, measures, *, conversion=None, empty_policy="error"))]
fn prediction_range_from_training(
    samples: RealArray2,
    measures: RealArray2,
    conversion: Option<&Bound<'_, PyDict>>,
    empty_policy: &str,
) -> PyResult<PyPredictionRange> {
    let policy = match empty_policy {
        "error" => EmptyPredictionRangePolicy::Error,
        "reject_all" => EmptyPredictionRangePolicy::RejectAll,
        _ => {
            return Err(PyValueError::new_err(
                "empty_policy must be error or reject_all",
            ));
        }
    };
    Ok(PyPredictionRange {
        inner: PredictionRange::from_training(
            samples.as_array(),
            measures.as_array(),
            &super::conversion::policy_from_python(conversion)?,
            policy,
        )
        .map_err(native_error)?,
    })
}

/// Read one native inclusive uncertainty band and explicit calibration evidence without scalar coercion.
fn threshold_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ScoreThreshold> {
    let mut threshold = ScoreThreshold::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "interval" => threshold.interval = checked_extract(&value)?,
                "weights" => {
                    threshold.weights = if value.is_none() {
                        None
                    } else {
                        scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), "weights")?
                    }
                }
                "scoring" => {
                    threshold.scoring = super::sso::scoring_from_python(value.cast::<PyDict>()?)?
                }
                "calibration" => {
                    threshold.calibration = match value.extract::<String>()?.as_str() {
                        "unspecified" => CalibrationEvidence::Unspecified,
                        "observed_errors" => CalibrationEvidence::ObservedErrors,
                        "no_errors_conservative" => CalibrationEvidence::NoErrorsConservative,
                        "no_errors_empirical" => CalibrationEvidence::NoErrorsEmpirical,
                        "insufficient_evidence" => CalibrationEvidence::InsufficientEvidence,
                        _ => return Err(PyValueError::new_err("invalid calibration evidence")),
                    }
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown uncertainty threshold option: {name}"
                    )));
                }
            }
        }
    }
    Ok(threshold)
}

/// Select detailed-model rows using native inclusive deficit-score bands and explicit calibration evidence.
/// Conservative no-error or insufficient-evidence policies select every row. None intervals otherwise disable a group.
#[pyfunction(signature = (samples, low_evaluation, *, performance=None, physical=None))]
fn score_threshold_decision<'py>(
    py: Python<'py>,
    samples: RealArray2,
    low_evaluation: &PyDesignEvaluation,
    performance: Option<&Bound<'_, PyDict>>,
    physical: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, numpy::PyArray1<bool>>> {
    let mut decision = ScoreThresholdDecision {
        performance: threshold_options(performance)?,
        physical: threshold_options(physical)?,
    };
    Ok(decision
        .select(samples.as_array(), &low_evaluation.inner)
        .map_err(native_error)?
        .into_pyarray(py))
}
