//! Stateful native composite evaluators. Evaluators report row counts as diagnostics.
//! Only logical design budgets stop a run.

use super::regions::{to_python, to_python_except};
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
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::{cell::RefCell, rc::Rc};

type ErrorSlot = Rc<RefCell<Option<PyErr>>>;

/// Immutable native prediction trust and retained training schema.
/// A missing training-data box means no training row satisfied every requirement.
#[pyclass(name = "PredictionRange", frozen, module = "designoptrs")]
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
            PredictionRange::TrainingBox(_) => "training-box",
            PredictionRange::TrustedBox { .. } => "trusted-box",
            PredictionRange::TrainingData { .. } => "training-data",
            PredictionRange::RejectAll => "reject-all",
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

/// Evaluate the sample batches of one SSO run with its `evaluator` argument.
///
/// Behavior: a `NativeEvaluator` runs natively on the samples of the run. Any other callable receives a
/// copied float64 sample matrix and returns a `DesignEvaluation`, whose record is copied. Both forms
/// report a failure in the same way: the first Python exception goes into `errors`, and the run receives
/// a callback failure. For a native error, that exception is the Python form of the error.
///
/// Theory: a Python call of a `NativeEvaluator` runs `NativeEvaluator.__call__`, which evaluates the same
/// native graph. The call copies the samples twice and the record once more, and it converts each
/// failure to a Python exception. The native form skips the Python round trip and the copies. After each
/// batch it moves the evaluator's own stored exception into `errors`, and it converts a native error with
/// `native_error`, as `__call__` does. So the results, the errors, and their order stay the same.
///
/// An optional `evaluator_snapshot` callable supplies the run-record snapshot (`DesignEvaluator::snapshot`).
pub(super) struct PythonEvaluator<'a, 'py> {
    py: Python<'py>,
    callback: Bound<'py, PyAny>,
    /// The native graph of `callback`, when `callback` is a `NativeEvaluator`.
    native: Option<SharedEvaluator>,
    errors: &'a RefCell<Option<PyErr>>,
    /// The host `evaluator_snapshot(evaluator)` callable, or None for no snapshot.
    snapshot: Option<Bound<'py, PyAny>>,
}

impl<'a, 'py> PythonEvaluator<'a, 'py> {
    /// Adapt the evaluator argument of a run, and unwrap a `NativeEvaluator` once for native calls.
    ///
    /// Inputs: the Python token, the evaluator callable, and the error slot of the run.
    /// Output: the adapter, or the extraction error of a busy `NativeEvaluator`.
    pub(super) fn new(
        py: Python<'py>,
        callback: Bound<'py, PyAny>,
        errors: &'a RefCell<Option<PyErr>>,
    ) -> PyResult<Self> {
        let native = if callback.is_instance_of::<PyNativeEvaluator>() {
            Some(callback.extract::<PyRef<'_, PyNativeEvaluator>>()?.shared())
        } else {
            None
        };
        Ok(Self {
            py,
            callback,
            native,
            errors,
            snapshot: None,
        })
    }

    /// Attach the optional host `evaluator_snapshot` callable of a run.
    ///
    /// Input: None (no snapshot) or a callable that receives the evaluator argument of the run.
    /// Output: this adapter with the snapshot. Error: `TypeError` for a value that is not callable.
    pub(super) fn with_snapshot(mut self, snapshot: Option<Bound<'py, PyAny>>) -> PyResult<Self> {
        if let Some(callback) = &snapshot
            && !callback.is_callable()
        {
            return Err(PyTypeError::new_err(
                "evaluator_snapshot must be callable or None",
            ));
        }
        self.snapshot = snapshot;
        Ok(self)
    }
}

impl DesignEvaluator for PythonEvaluator<'_, '_> {
    /// Call `evaluator_snapshot(evaluator)` once and keep the returned object, or return None without it.
    ///
    /// The run calls this once before its first batch. The returned Python object is the run-record
    /// value itself, shared and not copied, so `evaluator_snapshot` of the result is that same object;
    /// a returned None reads as None. A raised exception goes into `errors` and stops the run.
    fn snapshot(&self) -> Result<Option<designopt_core::EvaluationMetadata>> {
        let Some(callback) = &self.snapshot else {
            return Ok(None);
        };
        match callback.call1((self.callback.clone(),)) {
            Ok(value) if value.is_none() => Ok(None),
            Ok(value) => Ok(Some(designopt_core::EvaluationMetadata::new(
                super::PythonMetadata(value.unbind()),
            ))),
            Err(error) => callback_failure(self.errors, error),
        }
    }

    /// Return the checked deficit record of the finite input rows, preserving original callback failures.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        if let Some(native) = self.native.as_mut() {
            let result = native.evaluate(samples);
            // As in `NativeEvaluator.__call__`, a stored Python exception wins over the native result.
            if let Some(error) = native.take_error() {
                return callback_failure(self.errors, error);
            }
            return result.or_else(|error| callback_failure(self.errors, native_error(error)));
        }
        match self
            .callback
            .call1((samples.to_owned().into_pyarray(self.py),))
            .and_then(|value| {
                Ok(value
                    .extract::<PyRef<'_, PyDesignEvaluation>>()?
                    .inner
                    .clone())
            }) {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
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

/// Adapt a mutable one-to-many A-coordinate distance callback: one Python call per native distance request.
/// The callback receives an owned query vector and an owned candidate matrix with one row per candidate.
/// It returns one real distance per candidate row. Native code validates the length and every value.
struct PythonDistanceBatch {
    callback: Py<PyAny>,
    errors: ErrorSlot,
}
impl CompensationDistance for PythonDistanceBatch {
    /// Answer one pair as a single-row batch request and return its only distance.
    fn distance(&mut self, first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Result<f64> {
        let distances = self.distance_batch(first, second.insert_axis(Axis(0)))?;
        if distances.len() != 1 {
            return Err(DesignOptError::Numerical(
                "custom compensation distances must hold one value per candidate row".into(),
            ));
        }
        Ok(distances[0])
    }
    /// Pass the owned query and candidate matrix once and copy the returned real vector.
    fn distance_batch(
        &mut self,
        query: ArrayView1<'_, f64>,
        candidates: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>> {
        Python::attach(|py| {
            match self
                .callback
                .bind(py)
                .call1((
                    query.to_owned().into_pyarray(py),
                    candidates.to_owned().into_pyarray(py),
                ))
                .and_then(|value| Ok(value.extract::<RealArray1>()?.0))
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
    /// A pair or batch Python distance. The two forms have different callback signatures.
    distance: Option<Box<dyn CompensationDistance>>,
    /// Python metadata of one start of a batched base call: `(call_metadata, row) -> metadata or None`.
    start_batch_row_metadata: Option<Box<StartBatchRowMetadata<'static>>>,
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
                .map(|value| &mut **value as &mut dyn CompensationDistance),
            start_batch_row_metadata: self
                .start_batch_row_metadata
                .as_mut()
                .map(|value| &mut **value as &mut StartBatchRowMetadata<'_>),
        }
    }
}

/// Share one stateful native child inside an acyclic composite graph on the creating Python thread.
#[derive(Clone)]
pub(super) struct SharedEvaluator(Rc<RefCell<Node>>);
impl DesignEvaluator for SharedEvaluator {
    /// Forward rows to the concrete native evaluator. A recursive call returns an error.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        self.0
            .try_borrow_mut()
            .map_err(|_| {
                DesignOptError::Evaluation(
                    "a native evaluator cannot recursively evaluate itself".into(),
                )
            })?
            .evaluate(samples)
    }
}

/// Own one heap-stored evaluator while shared child handles retain graph state.
enum Node {
    Prediction {
        evaluator: Box<FastForwardEvaluator<'static>>,
        errors: ErrorSlot,
    },
    Leaf {
        evaluator: Box<PythonLeaf>,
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
}
impl DesignEvaluator for Node {
    /// Execute the concrete native adapter with its optional callbacks.
    fn evaluate(&mut self, samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
        match self {
            Self::Prediction { evaluator, .. } => evaluator.evaluate(samples),
            Self::Leaf { evaluator, .. } => evaluator.evaluate(samples),
            Self::Multi { evaluator, .. } => evaluator.evaluate(samples),
            Self::Compensation {
                evaluator,
                callbacks,
                ..
            } => evaluator.evaluate_with_callbacks(samples, &mut callbacks.native()),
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
            Node::Compensation { errors, base, .. } => {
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
                .diagnostics()
                .map(|value| to_python(py, value))
                .transpose(),
            Node::Multi { evaluator, .. } => evaluator
                .diagnostics()
                .map(|value| {
                    // The two retained records receive checked wrappers, so serde skips them.
                    let output =
                        to_python_except(py, value, &["low_evaluation", "high_evaluation"])?
                            .into_bound(py)
                            .cast_into::<PyDict>()?;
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
        }
    }
}

/// Copy native compensation diagnostics and expose selected deficit records through their checked Python class.
/// Each row and the record serialize once; the replaced fields are None placeholders until their typed value is set.
/// Each retained base record also gets `evaluation_metadata`, the metadata of its verified base evaluation (see
/// `metadata_to_python`), or None. Serde skips that field, so the binding adds it.
pub(super) fn compensation_diagnostics(
    py: Python<'_>,
    value: &CompensationDiagnostics,
) -> PyResult<Py<PyAny>> {
    let output = to_python_except(py, value, &["samples"])?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    let samples = PyList::empty(py);
    for row in &value.samples {
        let item = to_python_except(
            py,
            row,
            &[
                "selected_evaluation",
                "base_evaluation_records_optimization",
            ],
        )?
        .into_bound(py)
        .cast_into::<PyDict>()?;
        item.set_item(
            "selected_evaluation",
            row.selected_evaluation
                .as_ref()
                .map(|value| PyDesignEvaluation {
                    inner: value.clone(),
                }),
        )?;
        let records = row
            .base_evaluation_records_optimization
            .as_ref()
            .map(|records| -> PyResult<Bound<'_, PyList>> {
                let list = PyList::empty(py);
                for record in records {
                    let entry = to_python(py, record)?
                        .into_bound(py)
                        .cast_into::<PyDict>()?;
                    entry.set_item(
                        "evaluation_metadata",
                        super::metadata_to_python(py, record.evaluation_metadata.as_ref())?,
                    )?;
                    list.append(entry)?;
                }
                Ok(list)
            })
            .transpose()?;
        item.set_item("base_evaluation_records_optimization", records)?;
        samples.append(item)?;
    }
    output.set_item("samples", samples)?;
    Ok(output.into_any().unbind())
}

/// Own stateful native leaf or composite evaluators without cross-thread callback requirements.
/// Children share native state. Compensation can retain bounded warm-start caches across calls.
/// Calling the object returns checked deficits. `diagnostics` holds row counts and optional retained evidence.
#[pyclass(name = "NativeEvaluator", unsendable, module = "designoptrs")]
pub(super) struct PyNativeEvaluator {
    inner: SharedEvaluator,
}
impl PyNativeEvaluator {
    /// Borrow a stateful evaluator handle for a native workflow.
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
                evaluator: Box::new(evaluator),
                errors,
            }))),
        })
    }

    /// Mark an ordinary Python callable as a model leaf.
    #[staticmethod]
    fn leaf(callback: Py<PyAny>) -> Self {
        let errors = ErrorSlot::default();
        Self {
            inner: SharedEvaluator(Rc::new(RefCell::new(Node::Leaf {
                evaluator: Box::new(PythonLeaf {
                    callback,
                    errors: errors.clone(),
                }),
                errors,
            }))),
        }
    }

    /// Combine native children with a design-aware Boolean decision and explicit physical-fidelity policy.
    /// trust-low-fidelity keeps low physical deficits on unselected rows. It is the default, as in DesignOptPy.
    /// verify-all evaluates every physical row with high fidelity. Low-model rejection forces detailed replacement.
    #[staticmethod]
    #[pyo3(signature = (low, high, decision, *, physical_policy="trust-low-fidelity", retain_evaluations=false))]
    fn multi_fidelity(
        low: &Self,
        high: &Self,
        decision: Py<PyAny>,
        physical_policy: &str,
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
        evaluator.set_physical_policy(
            match designopt_core::choice!(physical_policy, ["verify-all", "trust-low-fidelity"]) {
                Some("verify-all") => PhysicalFidelityPolicy::VerifyAll,
                Some("trust-low-fidelity") => PhysicalFidelityPolicy::TrustLowFidelity,
                _ => {
                    return Err(PyValueError::new_err(
                        "physical_policy must be verify-all or trust-low-fidelity",
                    ));
                }
            },
        );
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

    /// Search bounded B-space coordinates for each fixed A-space row with the native sequential optimizer.
    /// Boolean a_mask selects A-space coordinates. Bounds cover B-space coordinates or the full design.
    /// The default native sequential quadratic solver can follow different trajectories from SciPy SLSQP.
    /// Custom scorers change ranking only. Custom distance receives copied A vectors and returns a real scalar.
    /// `distance_batch(query, candidates)` is the one-to-many form: one call per native distance request,
    /// returning one real per candidate row. It gives the same distances with fewer Python calls.
    /// Supply at most one of `distance` and `distance_batch`.
    /// With `options["batch_start_evaluation"]`, one base call evaluates all starts of an A-space row.
    /// `start_batch_row_metadata(call_metadata, row)` then returns the metadata of each start (row is zero-based
    /// within that call), or None. Without it a batched start has no metadata; a call without metadata makes no call.
    #[staticmethod]
    #[pyo3(signature = (base, a_mask, lower, upper, *, options=None, precomputed_designs=None, distance=None, distance_batch=None, scorers=None, start_batch_row_metadata=None))]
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
        precomputed_designs: Option<RealArray2>,
        distance: Option<Py<PyAny>>,
        distance_batch: Option<Py<PyAny>>,
        scorers: Option<&Bound<'_, PyDict>>,
        start_batch_row_metadata: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let space =
            CompensationSpace::new(a_mask.0.to_vec(), lower.0, upper.0).map_err(native_error)?;
        let options = compensation_options(options)?;
        let errors = ErrorSlot::default();
        // The pair form receives two A vectors. The batch form receives one query and a candidate matrix.
        let distance: Option<Box<dyn CompensationDistance>> = match (distance, distance_batch) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "supply distance or distance_batch, not both",
                ));
            }
            (Some(callback), None) => Some(Box::new(PythonDistance {
                callback,
                errors: errors.clone(),
            })),
            (None, Some(callback)) => Some(Box::new(PythonDistanceBatch {
                callback,
                errors: errors.clone(),
            })),
            (None, None) => None,
        };
        let mut callbacks = CallbackSet {
            distance,
            start_batch_row_metadata: start_batch_row_metadata
                .map(|callback| start_row_metadata(callback, errors.clone()))
                .transpose()?,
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
        let mut evaluator =
            CompensationEvaluator::new(base.shared(), space, options).map_err(native_error)?;
        if let Some(samples) = precomputed_designs {
            evaluator
                .set_precomputed_designs(samples.as_array())
                .map_err(native_error)?;
        }
        Ok(Self {
            inner: SharedEvaluator(Rc::new(RefCell::new(Node::Compensation {
                evaluator: Box::new(evaluator),
                base: base.shared(),
                callbacks,
                errors,
            }))),
        })
    }

    /// Evaluate finite sample-major rows and return checked deficits. Original Python callback exceptions propagate unchanged.
    fn __call__(&self, samples: RealArray2) -> PyResult<PyDesignEvaluation> {
        let result = self.shared().evaluate(samples.as_array());
        if let Some(error) = self.inner.take_error() {
            return Err(error);
        }
        Ok(PyDesignEvaluation {
            inner: result.map_err(native_error)?,
        })
    }

    /// Return copied latest adapter diagnostics, or None before the first attempt and for plain leaves.
    #[getter]
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner.diagnostics(py)
    }
}

/// Adapt a Python `start_batch_row_metadata(call_metadata, row)` callable as the native start-metadata hook.
///
/// Inputs: the callable and the error slot of the evaluator. The callable receives the Python form of the call
/// metadata (see `metadata_to_python`) and the zero-based row of one start in that call. It returns the metadata
/// of that start, which the start keeps shared, or None for no metadata. Output: the native hook; the first Python
/// exception is kept in `errors`. Error: `TypeError` for a value that is not callable.
fn start_row_metadata(
    callback: Py<PyAny>,
    errors: ErrorSlot,
) -> PyResult<Box<StartBatchRowMetadata<'static>>> {
    if !Python::attach(|py| callback.bind(py).is_callable()) {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "start_batch_row_metadata must be callable or None",
        ));
    }
    Ok(Box::new(
        move |metadata: &designopt_core::EvaluationMetadata, row: usize| {
            Python::attach(|py| {
                let reply = super::metadata_to_python(py, Some(metadata))
                    .and_then(|value| callback.bind(py).call1((value, row)));
                match reply {
                    Ok(value) if value.is_none() => Ok(None),
                    Ok(value) => Ok(Some(designopt_core::EvaluationMetadata::new(
                        super::PythonMetadata(value.unbind()),
                    ))),
                    Err(error) => callback_failure(&errors, error),
                }
            })
        },
    ))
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

/// Canonical names of `parameter-free metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const PARAMETER_FREE_METRIC_NAMES: &[&str] = &[
    "euclidean",
    "sqeuclidean",
    "cityblock",
    "chebyshev",
    "cosine",
    "correlation",
];

/// Canonical names of `pooled metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const POOLED_METRIC_NAMES: &[&str] = &["seuclidean", "mahalanobis"];

/// Canonical names of `parameterized metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const PARAMETERIZED_METRIC_NAMES: &[&str] = &["minkowski", "seuclidean", "mahalanobis"];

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
            match designopt_core::choice!(name.as_str(), PARAMETER_FREE_METRIC_NAMES) {
                Some("euclidean") => DistanceMetric::Euclidean,
                Some("sqeuclidean") => DistanceMetric::SquaredEuclidean,
                Some("cityblock") => DistanceMetric::Manhattan,
                Some("chebyshev") => DistanceMetric::Chebyshev,
                Some("cosine") => DistanceMetric::Cosine,
                Some("correlation") => DistanceMetric::Correlation,
                _ => {
                    return Err(PyValueError::new_err(
                        designopt_core::choice_names::unknown_choice(
                            "parameter-free metric",
                            name.as_str(),
                            PARAMETER_FREE_METRIC_NAMES,
                        ),
                    ));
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
            match designopt_core::choice!(
                tag.extract::<String>()?.as_str(),
                PARAMETERIZED_METRIC_NAMES
            ) {
                Some("minkowski") => DistanceMetric::Minkowski {
                    power: checked_extract(
                        &named
                            .get_item("power")?
                            .ok_or_else(|| PyValueError::new_err("missing power"))?,
                    )?,
                },
                Some("seuclidean") => DistanceMetric::StandardizedEuclidean {
                    variance: named
                        .get_item("variance")?
                        .ok_or_else(|| PyValueError::new_err("missing variance"))?
                        .extract::<RealArray1>()?
                        .0,
                },
                Some("mahalanobis") => DistanceMetric::Mahalanobis {
                    inverse_covariance: named
                        .get_item("inverse_covariance")?
                        .ok_or_else(|| PyValueError::new_err("missing inverse_covariance"))?
                        .extract::<RealArray2>()?
                        .0,
                },
                _ => {
                    return Err(PyValueError::new_err(
                        designopt_core::choice_names::unknown_choice(
                            "parameterized metric",
                            &tag.to_string(),
                            PARAMETERIZED_METRIC_NAMES,
                        ),
                    ));
                }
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
                metric = match designopt_core::choice!(
                    value.extract::<String>()?.as_str(),
                    POOLED_METRIC_NAMES
                ) {
                    Some("seuclidean") => StatisticalDistance::StandardizedEuclidean,
                    Some("mahalanobis") => StatisticalDistance::Mahalanobis,
                    _ => {
                        return Err(PyValueError::new_err(
                            designopt_core::choice_names::unknown_choice(
                                "pooled metric",
                                &value.to_string(),
                                POOLED_METRIC_NAMES,
                            ),
                        ));
                    }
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
        .is_ok_and(|value| value == "input-order")
    {
        return Ok(CompensationPathPolicy::InputOrder);
    }
    let dictionary = value.cast::<PyDict>()?;
    if dictionary.len() != 1 {
        return Err(PyValueError::new_err("path needs exactly nearest-neighbor"));
    }
    let value = dictionary
        .get_item("nearest-neighbor")?
        .ok_or_else(|| PyValueError::new_err("path needs input-order or nearest-neighbor"))?;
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

/// Canonical names of `selection_policy`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const SELECTION_POLICY_NAMES: &[&str] =
    &["performance-score", "physical-violation-then-performance"];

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
                "batch_start_evaluation" => {
                    options.batch_start_evaluation = checked_extract(&value)?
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
                "scoring" => options.scoring = compensation_scoring(Some(value.cast::<PyDict>()?))?,
                "selection_policy" => {
                    options.selection_policy = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        SELECTION_POLICY_NAMES
                    ) {
                        Some("performance-score") => CompensationSelectionPolicy::PerformanceScore,
                        Some("physical-violation-then-performance") => {
                            CompensationSelectionPolicy::PhysicalViolationThenPerformance
                        }
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "selection_policy",
                                    &value.to_string(),
                                    SELECTION_POLICY_NAMES,
                                ),
                            ));
                        }
                    }
                }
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
            match designopt_core::choice!(
                range.extract::<String>()?.as_str(),
                ["unrestricted", "reject-all"]
            ) {
                Some("unrestricted") => PredictionRange::Unrestricted,
                Some("reject-all") => PredictionRange::RejectAll,
                _ => {
                    return Err(PyValueError::new_err(
                        "prediction range needs PredictionRange, DesignBox, unrestricted, or reject-all",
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
    let policy = match designopt_core::choice!(empty_policy, ["error", "reject-all"]) {
        Some("error") => EmptyPredictionRangePolicy::Error,
        Some("reject-all") => EmptyPredictionRangePolicy::RejectAll,
        _ => {
            return Err(PyValueError::new_err(
                "empty_policy must be error or reject-all",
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

/// Canonical names of `calibration`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const CALIBRATION_NAMES: &[&str] = &[
    "unspecified",
    "observed-errors",
    "no-errors-conservative",
    "no-errors-empirical",
    "insufficient-evidence",
];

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
                    threshold.calibration = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        CALIBRATION_NAMES
                    ) {
                        Some("unspecified") => CalibrationEvidence::Unspecified,
                        Some("observed-errors") => CalibrationEvidence::ObservedErrors,
                        Some("no-errors-conservative") => CalibrationEvidence::NoErrorsConservative,
                        Some("no-errors-empirical") => CalibrationEvidence::NoErrorsEmpirical,
                        Some("insufficient-evidence") => CalibrationEvidence::InsufficientEvidence,
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "calibration",
                                    &value.to_string(),
                                    CALIBRATION_NAMES,
                                ),
                            ));
                        }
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
