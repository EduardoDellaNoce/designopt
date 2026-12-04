//! Frozen Python region providers with explicit detached snapshots and native geometric validation.
//!
//! Threads: a native region must be able to cross threads, so each provider is `Send + Sync`. It
//! holds Python objects (`Py`), which may cross threads, and an error slot behind a mutex. Python
//! callbacks run only on the thread that created the provider, the owner thread. A native worker
//! thread that queries the provider receives a `CallbackFailure` and runs no Python code. Without
//! this check, the worker could wait for the Python interpreter while the owner thread waits for
//! the worker.

use super::regions::{PyCandidateRegion, geometry_options, region_error, to_python};
use super::scalars::checked_extract;
use super::{BooleanArray1, PyDesignBox, RealArray1, RealArray2, native_error};
use designopt_regions::*;
use ndarray::{Array1, ArrayView1, ArrayView2, Ix1};
use numpy::{AllowTypeChange, IntoPyArray, PyArrayLike};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::RngCore;
use serde_json::Value;
use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, ThreadId};

/// The first original Python exception of the callbacks of one region. It never affects geometry.
pub(super) type ErrorSlot = Arc<Mutex<Option<PyErr>>>;

/// Return the exception of an error slot and leave the slot empty.
fn take_error(errors: &ErrorSlot) -> Option<PyErr> {
    errors.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// Return a typed callback failure when a Python callback would run outside its owner thread.
fn check_owner(owner: ThreadId, operation: &str) -> RegionResult<()> {
    if thread::current().id() != owner {
        return Err(RegionError::CallbackFailure {
            operation: operation.into(),
            message: "Python region callback used outside its owner thread".into(),
        });
    }
    Ok(())
}

/// Require one named protocol field without replacing absent evidence with invented defaults.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("region provider result requires {name}")))
}

/// Reject unknown protocol fields before parsing their independent typed values.
fn fields(dictionary: &Bound<'_, PyDict>, allowed: &[&str]) -> PyResult<()> {
    for (key, _) in dictionary {
        let name: String = key.extract()?;
        if !allowed.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown region provider field: {name}"
            )));
        }
    }
    Ok(())
}

/// Retain the original Python exception in an observational slot and return a typed native callback failure.
fn callback_result<T>(errors: &ErrorSlot, operation: &str, value: PyResult<T>) -> RegionResult<T> {
    value.map_err(|error| {
        let mut first = errors.lock().unwrap_or_else(PoisonError::into_inner);
        if first.is_none() {
            *first = Some(error);
        }
        RegionError::CallbackFailure {
            operation: operation.into(),
            message: "Python region callback raised an exception".into(),
        }
    })
}

/// Copy finite JSON-compatible descriptor or cut metadata. Numerical evidence never passes through this conversion.
fn metadata_value(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    let py = value.py();
    let keywords = PyDict::new(py);
    keywords.set_item("allow_nan", false)?;
    let json: String = PyModule::import(py, "json")?
        .getattr("dumps")?
        .call((value,), Some(&keywords))?
        .extract()?;
    serde_json::from_str(&json).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Parse implementation metadata and an explicit metadata-only or registry-dependent restoration policy.
fn descriptor(value: &Bound<'_, PyAny>) -> PyResult<RegionDescriptor> {
    let dictionary = value.cast::<PyDict>()?;
    fields(
        dictionary,
        &[
            "implementation",
            "schema_version",
            "configuration",
            "restore",
        ],
    )?;
    let mut output = RegionDescriptor::new(
        required(dictionary, "implementation")?.extract::<String>()?,
        checked_extract::<u32>(&required(dictionary, "schema_version")?)?,
        metadata_value(&required(dictionary, "configuration")?)?,
    )
    .map_err(region_error)?;
    if let Some(restore) = dictionary.get_item("restore")? {
        let restore = restore.cast::<PyDict>()?;
        fields(restore, &["kind", "key", "version"])?;
        let policy = match designopt_core::choice!(
            required(restore, "kind")?.extract::<String>()?.as_str(),
            ["metadata-only", "requires-registry"]
        ) {
            Some("metadata-only") => {
                if restore.len() != 1 {
                    return Err(PyValueError::new_err(
                        "metadata-only restore accepts only kind",
                    ));
                }
                RegionRestorePolicy::MetadataOnly
            }
            Some("requires-registry") => RegionRestorePolicy::RequiresRegistry {
                key: required(restore, "key")?.extract()?,
                version: checked_extract(&required(restore, "version")?)?,
            },
            _ => {
                return Err(PyValueError::new_err(
                    "restore kind must be metadata-only or requires-registry",
                ));
            }
        };
        output = output.with_restore_policy(policy).map_err(region_error)?;
    }
    Ok(output)
}

/// Parse independent actual Boolean capabilities; omitted capabilities remain natively unavailable.
fn capabilities(value: &Bound<'_, PyAny>) -> PyResult<RegionCapabilities> {
    let mut output = RegionCapabilities::default();
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "sampling" => output.sampling = checked_extract(&value)?,
            "rejection_sampling" => output.rejection_sampling = checked_extract(&value)?,
            "exact_measure" => output.exact_measure = checked_extract(&value)?,
            "measure" => output.measure = checked_extract(&value)?,
            "initialize" => output.initialize = checked_extract(&value)?,
            "growth" => output.growth = checked_extract(&value)?,
            "trimming" => output.trimming = checked_extract(&value)?,
            "geometry_change" => output.geometry_change = checked_extract(&value)?,
            "containment" => output.containment = checked_extract(&value)?,
            "exact_proposal_masks" => output.exact_proposal_masks = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown region capability: {name}"
                )));
            }
        }
    }
    Ok(output)
}

/// Parse copied finite region evidence through native shape and alignment validation.
fn definition(value: &Bound<'_, PyAny>) -> PyResult<Option<RegionDefinition>> {
    if value.is_none() {
        return Ok(None);
    }
    let dictionary = value.cast::<PyDict>()?;
    fields(dictionary, &["samples", "is_inside", "is_shape"])?;
    let mut output = RegionDefinition::new(
        required(dictionary, "samples")?.extract::<RealArray2>()?.0,
        required(dictionary, "is_inside")?
            .extract::<BooleanArray1>()?
            .0,
    )
    .map_err(region_error)?;
    if let Some(shape) = dictionary.get_item("is_shape")? {
        output = output
            .with_shape_mask(shape.extract::<BooleanArray1>()?.0)
            .map_err(region_error)?;
    }
    Ok(Some(output))
}

/// Parse frozen native configuration, including optional certified membership bounds and a complete dependency revision.
fn snapshot(value: &Bound<'_, PyAny>) -> PyResult<DynamicRegionSnapshot> {
    let dictionary = value.cast::<PyDict>()?;
    fields(
        dictionary,
        &[
            "descriptor",
            "bounds",
            "sampling_box",
            "membership_box",
            "definition",
            "capabilities",
            "complete_dependency_key",
        ],
    )?;
    let bounds = required(dictionary, "bounds")?
        .extract::<PyRef<'_, PyDesignBox>>()?
        .inner
        .clone();
    let proposal = required(dictionary, "sampling_box")?
        .extract::<PyRef<'_, PyDesignBox>>()?
        .inner
        .clone();
    let membership = required(dictionary, "membership_box")?;
    let membership = if membership.is_none() {
        None
    } else {
        Some(
            membership
                .extract::<PyRef<'_, PyDesignBox>>()?
                .inner
                .clone(),
        )
    };
    let evidence = dictionary
        .get_item("definition")?
        .map(|value| definition(&value))
        .transpose()?
        .flatten();
    let mut output = DynamicRegionSnapshot::new(
        descriptor(&required(dictionary, "descriptor")?)?,
        bounds,
        proposal,
        membership,
        evidence,
        capabilities(&required(dictionary, "capabilities")?)?,
    )
    .map_err(region_error)?;
    if let Some(key) = dictionary
        .get_item("complete_dependency_key")?
        .filter(|value| !value.is_none())
    {
        output = output
            .with_complete_dependency_key(key.extract::<String>()?)
            .map_err(region_error)?;
    }
    Ok(output)
}

/// Copy snapshot metadata and replace finite boxes with checked immutable Python wrappers.
fn snapshot_to_python<'py>(
    py: Python<'py>,
    value: &DynamicRegionSnapshot,
) -> PyResult<Bound<'py, PyDict>> {
    let output = to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?;
    output.set_item(
        "bounds",
        PyDesignBox {
            inner: value.bounds().clone(),
        },
    )?;
    output.set_item(
        "sampling_box",
        PyDesignBox {
            inner: value.sampling_box().clone(),
        },
    )?;
    output.set_item(
        "membership_box",
        value.membership_box().map(|inner| PyDesignBox {
            inner: inner.clone(),
        }),
    )?;
    Ok(output)
}

/// Copy a callback's semantic state through its explicit snapshot protocol, rejecting an identical returned holder.
fn detached(
    py: Python<'_>,
    value: &Py<PyAny>,
    operation: Option<&Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let output = if let Some(operation) = operation {
        operation.bind(py).call1((value.bind(py),))?
    } else {
        value.bind(py).call_method0("clone_region_snapshot")?
    };
    if output.is(value.bind(py)) {
        return Err(PyValueError::new_err(
            "region snapshots must return a separate provider holder with detached mutable state",
        ));
    }
    Ok(output.unbind())
}

/// Frozen Python provider identity. Native queries invoke detached copies and share only observational error storage.
///
/// `immutable` records the caller's declaration that the provider never changes its own state.
/// Then a working copy shares the same Python object, and no snapshot call runs.
/// `owner` is the thread that created the provider; its Python callbacks run only there.
struct PythonRegionProvider {
    provider: Py<PyAny>,
    clone: Option<Py<PyAny>>,
    immutable: bool,
    errors: ErrorSlot,
    owner: ThreadId,
}
impl PythonRegionProvider {
    /// Wrap a returned provider under the same explicit detachment operation, immutability declaration, and error sink.
    fn returned(
        &self,
        py: Python<'_>,
        provider: Bound<'_, PyAny>,
    ) -> Box<dyn DynamicRegionProvider> {
        Box::new(Self {
            provider: provider.unbind(),
            clone: self.clone.as_ref().map(|value| value.clone_ref(py)),
            immutable: self.immutable,
            errors: Arc::clone(&self.errors),
            owner: self.owner,
        })
    }
    /// Call one Python provider method and copy its typed output before leaving the native callback frame.
    /// Return a callback failure without a Python call outside the owner thread.
    fn invoke<T>(
        &self,
        operation: &str,
        call: impl for<'py> FnOnce(Python<'py>, &Bound<'py, PyAny>) -> PyResult<T>,
    ) -> RegionResult<T> {
        check_owner(self.owner, operation)?;
        Python::attach(|py| {
            callback_result(&self.errors, operation, call(py, self.provider.bind(py)))
        })
    }
}

/// Canonical names of `provider geometry status`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const PROVIDER_GEOMETRY_STATUS_NAMES: &[&str] = &[
    "work-limit",
    "degenerate",
    "arithmetic-unavailable",
    "hull-consistency",
    "capability-unavailable",
    "membership-tolerance",
];

/// Optional native failure status name returned by a provider proof, matched under the choice-name rule of `designopt_core::choice_names`.
fn status(value: &Bound<'_, PyAny>) -> PyResult<Option<GeometryStatus>> {
    if value.is_none() {
        return Ok(None);
    }
    Ok(Some(
        match designopt_core::choice!(
            value.extract::<String>()?.as_str(),
            PROVIDER_GEOMETRY_STATUS_NAMES
        ) {
            Some("work-limit") => GeometryStatus::WorkLimit,
            Some("degenerate") => GeometryStatus::Degenerate,
            Some("arithmetic-unavailable") => GeometryStatus::ArithmeticUnavailable,
            Some("hull-consistency") => GeometryStatus::HullConsistency,
            Some("capability-unavailable") => GeometryStatus::CapabilityUnavailable,
            Some("membership-tolerance") => GeometryStatus::MembershipTolerance,
            _ => {
                return Err(PyValueError::new_err(
                    designopt_core::choice_names::unknown_choice(
                        "provider geometry status",
                        &value.to_string(),
                        PROVIDER_GEOMETRY_STATUS_NAMES,
                    ),
                ));
            }
        },
    ))
}

/// Parse optional actual provider work. Missing fields remain None rather than becoming zero counters.
fn work(value: &Bound<'_, PyAny>) -> PyResult<Option<DynamicWorkEvidence>> {
    if value.is_none() {
        return Ok(None);
    }
    let mut output = DynamicWorkEvidence::default();
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "geometry_cells" => output.geometry_cells = checked_extract(&value)?,
            "candidates" => output.candidates = checked_extract(&value)?,
            "membership_evaluations" => output.membership_evaluations = checked_extract(&value)?,
            "callback_calls" => output.callback_calls = checked_extract(&value)?,
            "elapsed_seconds" => output.elapsed_seconds = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown provider work field: {name}"
                )));
            }
        }
    }
    Ok(Some(output))
}

/// Canonical names of the provider sampling terminations, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const SAMPLING_TERMINATION_NAMES: &[&str] = &[
    "complete",
    "proposal-limit",
    "batch-limit",
    "no-seed",
    "direction-limit",
];

/// Parse a complete native sampler report, preserving real counts, termination, optional history, and copied arrays.
fn sampling_result(value: &Bound<'_, PyAny>) -> PyResult<RegionSamplingResult> {
    let dictionary = value.cast::<PyDict>()?;
    fields(
        dictionary,
        &[
            "samples",
            "padding_samples",
            "requested",
            "attempted_count",
            "batches",
            "direction_draws",
            "termination",
            "history",
            "elapsed_seconds",
        ],
    )?;
    let history = required(dictionary, "history")?;
    let history = if history.is_none() {
        None
    } else {
        let mut records = Vec::new();
        for item in history.try_iter()? {
            let item = item?;
            let item = item.cast::<PyDict>()?;
            fields(item, &["accepted", "proposals", "batches"])?;
            records.push(RegionSamplingRecord {
                accepted: checked_extract(&required(item, "accepted")?)?,
                proposals: checked_extract(&required(item, "proposals")?)?,
                batches: checked_extract(&required(item, "batches")?)?,
            });
        }
        Some(records)
    };
    Ok(RegionSamplingResult {
        samples: required(dictionary, "samples")?.extract::<RealArray2>()?.0,
        padding_samples: required(dictionary, "padding_samples")?
            .extract::<RealArray2>()?
            .0,
        requested: checked_extract(&required(dictionary, "requested")?)?,
        attempted_count: checked_extract(&required(dictionary, "attempted_count")?)?,
        batches: checked_extract(&required(dictionary, "batches")?)?,
        direction_draws: checked_extract(&required(dictionary, "direction_draws")?)?,
        termination: {
            let given = required(dictionary, "termination")?.extract::<String>()?;
            match designopt_core::choice!(given.as_str(), SAMPLING_TERMINATION_NAMES) {
                Some("complete") => RegionSamplingTermination::Complete,
                Some("proposal-limit") => RegionSamplingTermination::ProposalLimit,
                Some("batch-limit") => RegionSamplingTermination::BatchLimit,
                Some("no-seed") => RegionSamplingTermination::NoSeed,
                Some("direction-limit") => RegionSamplingTermination::DirectionLimit,
                _ => {
                    return Err(PyValueError::new_err(
                        designopt_core::choice_names::unknown_choice(
                            "provider sampling termination",
                            &given,
                            SAMPLING_TERMINATION_NAMES,
                        ),
                    ));
                }
            }
        },
        history,
        elapsed_seconds: checked_extract(&required(dictionary, "elapsed_seconds")?)?,
    })
}

/// Parse a complete native measure report without estimating counts or replacing absent exact-hit evidence.
fn measure_result(value: &Bound<'_, PyAny>) -> PyResult<MeasureEstimate> {
    let dictionary = value.cast::<PyDict>()?;
    fields(
        dictionary,
        &[
            "value",
            "sample_count",
            "evaluations",
            "seed",
            "standard_error",
            "exact",
            "inside_count",
            "confidence_level",
            "fraction_interval",
            "measure_interval",
            "cache_hit",
        ],
    )?;
    Ok(MeasureEstimate {
        confidence_level: checked_extract(&required(dictionary, "confidence_level")?)?,
        fraction_interval: checked_extract(&required(dictionary, "fraction_interval")?)?,
        measure_interval: checked_extract(&required(dictionary, "measure_interval")?)?,
        cache_hit: checked_extract(&required(dictionary, "cache_hit")?)?,
        value: checked_extract(&required(dictionary, "value")?)?,
        sample_count: checked_extract(&required(dictionary, "sample_count")?)?,
        evaluations: checked_extract(&required(dictionary, "evaluations")?)?,
        seed: checked_extract(&required(dictionary, "seed")?)?,
        standard_error: checked_extract(&required(dictionary, "standard_error")?)?,
        exact: checked_extract(&required(dictionary, "exact")?)?,
        inside_count: checked_extract(&required(dictionary, "inside_count")?)?,
        // `DynamicRegion::measure` replaces this placeholder with the requested batch size.
        evaluation_batch_size: None,
    })
}

/// Detached data-only custom trimming state. Native clones own all metadata and never retain a live Python payload.
#[derive(Clone)]
struct DataCut(Value);
impl DynamicCutPayload for DataCut {
    /// Copy immutable JSON-compatible cut state into an independently owned native payload.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        Ok(Box::new(self.clone()))
    }
    /// Inspect only the payload type for a checked data-only Python conversion.
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl DynamicRegionProvider for PythonRegionProvider {
    /// Detach every mutable semantic capture through the required explicit Python snapshot operation.
    /// A provider declared immutable shares its Python object instead, without a Python call.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.invoke("clone_region_snapshot", |py, provider| {
            if self.immutable {
                return Ok(self.returned(py, provider.clone()));
            }
            Ok(self.returned(
                py,
                detached(py, &self.provider, self.clone.as_ref())?.into_bound(py),
            ))
        })
    }
    /// Copy provider configuration and validate it through native snapshot construction.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        self.invoke("config_snapshot", |_, provider| {
            snapshot(&provider.call_method0("config_snapshot")?)
        })
    }
    /// Copy finite query rows into Python and copy aligned actual Boolean labels and real ranking scores back.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.invoke("classify", |py, provider| {
            let result =
                provider.call_method1("classify", (samples.to_owned().into_pyarray(py),))?;
            let result = result.cast::<PyDict>()?;
            fields(result, &["is_inside", "score"])?;
            Ok(RegionClassification {
                is_inside: required(result, "is_inside")?.extract::<BooleanArray1>()?.0,
                score: required(result, "score")?.extract::<RealArray1>()?.0,
            })
        })
    }
    /// Invoke declared direct sampling with a native-derived seed and complete checked native result evidence.
    fn sample(
        &mut self,
        count: usize,
        rng: &mut dyn RngCore,
        options: &RegionSamplingOptions,
    ) -> RegionResult<RegionSamplingResult> {
        self.invoke("sample", |py, provider| {
            sampling_result(
                &provider
                    .call_method1("sample", (count, rng.next_u64(), to_python(py, options)?))?,
            )
        })
    }
    /// Query a strict optional real exact measure; native code checks its ambient measure domain.
    fn exact_measure(&mut self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        self.invoke("exact_measure", |py, provider| {
            checked_extract(&provider.call_method1("exact_measure", (to_python(py, policy)?,))?)
        })
    }
    /// Copy explicit measure controls into Python and preserve actual provider counts and optional exact-hit evidence.
    fn measure(
        &mut self,
        options: &MeasureOptions,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<MeasureEstimate> {
        self.invoke("measure", |py, provider| {
            measure_result(
                &provider
                    .call_method1("measure", (to_python(py, options)?, to_python(py, policy)?))?,
            )
        })
    }
    /// Initialize the provider's actual rule from copied immutable box geometry under native validation.
    fn initialize_from_box(
        &mut self,
        initial: &designopt_core::DesignBox,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.invoke("initialize_from_box", |py, provider| {
            Ok(self.returned(
                py,
                provider.call_method1(
                    "initialize_from_box",
                    (
                        PyDesignBox {
                            inner: initial.clone(),
                        },
                        to_python(py, policy)?,
                    ),
                )?,
            ))
        })
    }
    /// Grow detached provider state and return its actual new rule for native freezing and containment checks.
    fn expanded(
        &mut self,
        rate: f64,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.invoke("expanded", |py, provider| {
            Ok(self.returned(
                py,
                provider.call_method1("expanded", (rate, to_python(py, policy)?))?,
            ))
        })
    }
    /// Copy trimming evidence and preserve each exact removal mask with independently owned data-only update state.
    fn propose_trimming(
        &mut self,
        samples: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        self.invoke("propose_trimming", |py, provider| {
            let values = provider.call_method1(
                "propose_trimming",
                (
                    samples.to_owned().into_pyarray(py),
                    target,
                    keep.to_owned().into_pyarray(py),
                    to_python(py, policy)?,
                ),
            )?;
            let mut output = Vec::new();
            for item in values.try_iter()? {
                let item = item?;
                let item = item.cast::<PyDict>()?;
                fields(item, &["removal", "metadata", "payload"])?;
                output.push(DynamicTrimmingProposal {
                    removal: required(item, "removal")?.extract::<BooleanArray1>()?.0,
                    metadata: metadata_value(&required(item, "metadata")?)?,
                    payload: Box::new(DataCut(metadata_value(&required(item, "payload")?)?)),
                });
            }
            Ok(output)
        })
    }
    /// Apply detached cut data together to owned evidence rows and preserve actual trial or final provider geometry.
    fn apply_trimmings(
        &mut self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        payloads: &[Box<dyn DynamicCutPayload>],
        trial: bool,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.invoke("apply_trimmings", |py, provider| {
            let data = PyList::empty(py);
            for payload in payloads {
                let payload = payload
                    .as_any()
                    .downcast_ref::<DataCut>()
                    .ok_or_else(|| PyTypeError::new_err("foreign dynamic cut payload"))?;
                data.append(to_python(py, &payload.0)?)?;
            }
            Ok(self.returned(
                py,
                provider.call_method1(
                    "apply_trimmings",
                    (
                        samples.to_owned().into_pyarray(py),
                        retained.to_owned().into_pyarray(py),
                        data,
                        trial,
                        to_python(py, policy)?,
                    ),
                )?,
            ))
        })
    }
    /// Retain provider-defined whole-set change evidence separately from native metrics and native solver counters.
    fn geometry_change(
        &mut self,
        current: &Region,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        self.invoke("geometry_change", |py, provider| {
            let value = provider.call_method1(
                "geometry_change",
                (
                    PyCandidateRegion {
                        inner: current.clone(),
                    },
                    to_python(py, policy)?,
                ),
            )?;
            let value = value.cast::<PyDict>()?;
            fields(
                value,
                &[
                    "change",
                    "complete",
                    "status",
                    "metric",
                    "work",
                    "numerical_tolerance",
                ],
            )?;
            Ok(DynamicGeometryEvidence {
                change: checked_extract(&required(value, "change")?)?,
                complete: checked_extract(&required(value, "complete")?)?,
                status: status(&required(value, "status")?)?,
                metric: required(value, "metric")?.extract()?,
                work: work(&required(value, "work")?)?,
                numerical_tolerance: checked_extract(&required(value, "numerical_tolerance")?)?,
            })
        })
    }
    /// Copy a provider's explicit containment proof and optional work; sampled agreement is not converted into a proof.
    fn geometry_subset_evidence(
        &mut self,
        container: &Region,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        self.invoke("geometry_subset_evidence", |py, provider| {
            let value = provider.call_method1(
                "geometry_subset_evidence",
                (
                    PyCandidateRegion {
                        inner: container.clone(),
                    },
                    to_python(py, policy)?,
                ),
            )?;
            let value = value.cast::<PyDict>()?;
            fields(
                value,
                &["is_subset", "complete", "status", "method", "work"],
            )?;
            Ok(DynamicSubsetEvidence {
                is_subset: checked_extract(&required(value, "is_subset")?)?,
                complete: checked_extract(&required(value, "complete")?)?,
                status: status(&required(value, "status")?)?,
                method: required(value, "method")?.extract()?,
                work: work(&required(value, "work")?)?,
            })
        })
    }
}

/// Analytical score callback whose explicit snapshot operation detaches mutable models and closure captures.
/// A score declared immutable shares its Python object between working copies.
/// `owner` is the thread that created the score; its Python callbacks run only there.
struct PythonAnalyticalScore {
    callback: Py<PyAny>,
    clone: Option<Py<PyAny>>,
    immutable: bool,
    errors: ErrorSlot,
    owner: ThreadId,
}
impl AnalyticalScoreProvider for PythonAnalyticalScore {
    /// Copy score state through the explicit protocol; immutable code can remain shared by the provider author.
    /// A declared immutable score skips the snapshot call and shares the same Python object.
    /// Return a callback failure without a Python call outside the owner thread.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        check_owner(self.owner, "clone_region_snapshot")?;
        Python::attach(|py| {
            callback_result(
                &self.errors,
                "clone_region_snapshot",
                (|| -> PyResult<_> {
                    let callback = if self.immutable {
                        self.callback.clone_ref(py)
                    } else {
                        detached(py, &self.callback, self.clone.as_ref())?
                    };
                    Ok(Box::new(Self {
                        callback,
                        clone: self.clone.as_ref().map(|value| value.clone_ref(py)),
                        immutable: self.immutable,
                        errors: Arc::clone(&self.errors),
                        owner: self.owner,
                    }) as Box<dyn AnalyticalScoreProvider>)
                })(),
            )
        })
    }
    /// Return copied real scores from owned finite rows; native analytical geometry derives authoritative labels.
    ///
    /// The callback output must be an integer or real array; Boolean, complex, string, and object
    /// values are rejected. One `numpy.asarray` call and one kind check serve both the rejection
    /// and the float64 conversion, because the converted array is already an ndarray.
    /// Return a callback failure without a Python call outside the owner thread.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        check_owner(self.owner, "analytical_score")?;
        Python::attach(|py| {
            callback_result(
                &self.errors,
                "analytical_score",
                self.callback
                    .bind(py)
                    .call1((samples.to_owned().into_pyarray(py),))
                    .and_then(|value| {
                        let numpy = PyModule::import(py, "numpy")?;
                        let raw = numpy.call_method1("asarray", (&value,))?;
                        let kind: String = raw.getattr("dtype")?.getattr("kind")?.extract()?;
                        if !matches!(kind.as_str(), "i" | "u" | "f") {
                            return Err(PyValueError::new_err(
                                "score_function must return real scores without NaN",
                            ));
                        }
                        // The kind is real, so the checked RealArray1 conversion reduces to this dimension check and copy.
                        let scores: PyArrayLike<'_, f64, Ix1, AllowTypeChange> = raw.extract()?;
                        Ok(scores.as_array().to_owned())
                    }),
            )
        })
    }
}

/// Expose an observational error sink around the native analytical implementation without repeating its mathematics.
/// The retained inner native region is frozen. Its callbacks execute only through its own detached working copies.
struct AnalyticalForwarder {
    inner: DynamicRegion,
    errors: ErrorSlot,
}
impl DynamicRegionProvider for AnalyticalForwarder {
    /// Share only immutable retained native geometry; the inner native wrapper detaches callback state before each query.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(Self {
            inner: self.inner.clone(),
            errors: Arc::clone(&self.errors),
        }))
    }
    /// Copy native analytical metadata without accessing or changing retained Python score state.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        Ok(self.inner.snapshot().clone())
    }
    /// Report the unavailable score of the native analytical region.
    fn score_is_unavailable(&self) -> bool {
        self.inner.score_is_unavailable()
    }
    /// Delegate all analytical membership mathematics and validation to the native analytical region.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.inner.classify(samples)
    }
}

/// Recover only observational Python errors through the approved native provider inspection API.
/// This never invokes or mutates retained provider geometry.
pub(super) fn take_region_error<'a>(
    regions: impl IntoIterator<Item = &'a Region>,
) -> Option<PyErr> {
    for region in regions {
        if let Some(region) = region.as_dynamic() {
            let provider = region.provider_as_any();
            let errors = provider
                .downcast_ref::<PythonRegionProvider>()
                .map(|value| &value.errors)
                .or_else(|| {
                    provider
                        .downcast_ref::<AnalyticalForwarder>()
                        .map(|value| &value.errors)
                });
            if let Some(error) = errors.and_then(take_error) {
                return Some(error);
            }
        }
    }
    None
}

/// Map a direct region operation while recovering its original Python callback exception first.
pub(super) fn finish<T>(result: RegionResult<T>, regions: &[&Region]) -> PyResult<T> {
    if let Some(error) = take_region_error(regions.iter().copied()) {
        return Err(error);
    }
    result.map_err(region_error)
}

/// Recover original dynamic callback errors before mapping a high-level native workflow failure.
pub(super) fn finish_native<T>(
    result: designopt_core::Result<T>,
    regions: &[Region],
) -> PyResult<T> {
    if let Some(error) = take_region_error(regions) {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Reject a snapshot callback together with an immutability declaration, because the declaration replaces every snapshot.
fn immutable_without_snapshot(immutable: bool, snapshot: &Option<Py<PyAny>>) -> PyResult<()> {
    if immutable && snapshot.is_some() {
        return Err(PyValueError::new_err(
            "an immutable provider shares one object, so it accepts no snapshot callback",
        ));
    }
    Ok(())
}

/// Freeze a Python provider through an explicit independent snapshot operation and native configuration comparison.
/// The provider defines actual geometry. Metadata alone does not define unsampled membership.
///
/// `immutable=True` declares that the provider and every provider it returns never change their own state.
/// Each native query then uses the same Python object, without a `clone_region_snapshot` call.
/// The default False keeps one detached working copy per query. A provider that declares itself
/// immutable but changes its state can change frozen geometry, so the declaration is the caller's contract.
/// Otherwise the provider needs `clone_region_snapshot()` or a `snapshot(provider)` callback; `immutable=True`
/// together with `snapshot` raises ValueError.
#[pyfunction(name = "dynamic_region", signature = (provider, *, snapshot=None, immutable=false))]
fn py_dynamic_region(
    provider: Py<PyAny>,
    snapshot: Option<Py<PyAny>>,
    #[pyo3(from_py_with = checked_extract)] immutable: bool,
) -> PyResult<PyCandidateRegion> {
    immutable_without_snapshot(immutable, &snapshot)?;
    let errors = ErrorSlot::default();
    let result = DynamicRegion::new(Box::new(PythonRegionProvider {
        provider,
        clone: snapshot,
        immutable,
        errors: Arc::clone(&errors),
        owner: thread::current().id(),
    }));
    if let Some(error) = take_error(&errors) {
        return Err(error);
    }
    Ok(PyCandidateRegion {
        inner: Region::Dynamic(result.map_err(region_error)?),
    })
}

/// Freeze native analytical score membership with optional proposal-box intersection and explicit score-state detachment.
/// Nonpositive scores define membership. Without box intersection, accepted rows can lie outside the declared domain.
/// `immutable=True` declares that the score callback never changes its state; queries then share it without a snapshot call.
#[pyfunction(name = "analytical_region", signature = (domain, *, score=None, sampling_bounds=None, consider_sampling_box=true, descriptor=None, snapshot=None, immutable=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Independent Python keywords expose geometry, metadata, and score-state controls."
)]
fn py_analytical_region(
    domain: &PyDesignBox,
    score: Option<Py<PyAny>>,
    sampling_bounds: Option<&PyDesignBox>,
    #[pyo3(from_py_with = checked_extract)] consider_sampling_box: bool,
    descriptor: Option<&Bound<'_, PyAny>>,
    snapshot: Option<Py<PyAny>>,
    #[pyo3(from_py_with = checked_extract)] immutable: bool,
) -> PyResult<PyCandidateRegion> {
    if score.is_none() && snapshot.is_some() {
        return Err(PyValueError::new_err(
            "an analytical snapshot callback requires a score provider",
        ));
    }
    immutable_without_snapshot(immutable, &snapshot)?;
    let descriptor = descriptor.map(self::descriptor).transpose()?.map_or_else(
        || {
            RegionDescriptor::new("python.analytical", 1, Value::Object(Default::default()))
                .map_err(region_error)
        },
        Ok,
    )?;
    let errors = ErrorSlot::default();
    let score = score.map(|callback| {
        Box::new(PythonAnalyticalScore {
            callback,
            clone: snapshot,
            immutable,
            errors: Arc::clone(&errors),
            owner: thread::current().id(),
        }) as Box<dyn AnalyticalScoreProvider>
    });
    let result = designopt_regions::analytical_region(
        descriptor,
        domain.inner.clone(),
        sampling_bounds.map(|value| value.inner.clone()),
        consider_sampling_box,
        score,
    )
    .and_then(|inner| {
        DynamicRegion::new(Box::new(AnalyticalForwarder {
            inner,
            errors: Arc::clone(&errors),
        }))
    });
    if let Some(error) = take_error(&errors) {
        return Err(error);
    }
    Ok(PyCandidateRegion {
        inner: Region::Dynamic(result.map_err(region_error)?),
    })
}

/// Checked immutable metadata that contains no executable provider and makes no portable restoration claim.
#[pyclass(name = "RegionMetadata", frozen, module = "designoptrs")]
struct PyRegionMetadata {
    inner: DynamicRegionExport,
}
#[pymethods]
impl PyRegionMetadata {
    /// Parse and validate data-only JSON metadata without importing modules or running callback restoration.
    #[staticmethod]
    fn from_json(metadata: &str) -> PyResult<Self> {
        Ok(Self {
            inner: DynamicRegionExport::from_json(metadata).map_err(region_error)?,
        })
    }
    /// Encode finite data-only metadata; callback code and captured state are absent from this export.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|error| PyValueError::new_err(error.to_string()))
    }
    /// Return copied snapshot fields with immutable checked boxes and owned finite evidence arrays.
    #[getter]
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        snapshot_to_python(py, self.inner.snapshot())
    }
    /// Return complete copied export provenance, including false executable and portable-restoration flags.
    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = to_python(py, &self.inner)?
            .into_bound(py)
            .cast_into::<PyDict>()?;
        output.set_item("snapshot", snapshot_to_python(py, self.inner.snapshot())?)?;
        Ok(output)
    }
}

/// Explicit mutable restore registry. Metadata names never trigger automatic imports or arbitrary execution.
#[pyclass(name = "RegionRegistry", unsendable, module = "designoptrs")]
struct PyRegionRegistry {
    inner: RegionRegistry,
    errors: ErrorSlot,
}
#[pymethods]
impl PyRegionRegistry {
    /// Construct an empty native registry; restoration remains unavailable until an explicit matching entry exists.
    #[new]
    fn new() -> Self {
        Self {
            inner: RegionRegistry::new(),
            errors: ErrorSlot::default(),
        }
    }
    /// Register a restore callback receiving copied snapshot data and returning an actual independently snapshot-capable provider.
    /// A supplied snapshot callback detaches returned provider state. Otherwise clone_region_snapshot is required.
    /// `immutable=True` declares restored providers immutable, as in `dynamic_region`.
    #[pyo3(signature = (key, version, restore, *, snapshot=None, immutable=false))]
    fn register(
        &mut self,
        key: &str,
        #[pyo3(from_py_with = checked_extract)] version: u32,
        restore: Py<PyAny>,
        snapshot: Option<Py<PyAny>>,
        #[pyo3(from_py_with = checked_extract)] immutable: bool,
    ) -> PyResult<()> {
        immutable_without_snapshot(immutable, &snapshot)?;
        let errors = Arc::clone(&self.errors);
        self.inner
            .register(key, version, move |configuration| {
                Python::attach(|py| {
                    callback_result(
                        &errors,
                        "registry_restore",
                        (|| -> PyResult<_> {
                            let provider = restore
                                .bind(py)
                                .call1((snapshot_to_python(py, configuration)?,))?;
                            Ok(Box::new(PythonRegionProvider {
                                provider: provider.unbind(),
                                clone: snapshot.as_ref().map(|value| value.clone_ref(py)),
                                immutable,
                                errors: Arc::clone(&errors),
                                owner: thread::current().id(),
                            })
                                as Box<dyn DynamicRegionProvider>)
                        })(),
                    )
                })
            })
            .map_err(region_error)
    }
    /// Restore through an explicitly registered matching key/version; native code requires exact declared snapshot agreement.
    fn restore(&mut self, metadata: &PyRegionMetadata) -> PyResult<PyCandidateRegion> {
        let result = self.inner.restore(&metadata.inner);
        if let Some(error) = take_error(&self.errors) {
            return Err(error);
        }
        Ok(PyCandidateRegion {
            inner: Region::Dynamic(result.map_err(region_error)?),
        })
    }
}

/// Return checked frozen dynamic metadata without exporting provider code or captured Python state.
#[pyfunction(name = "region_metadata")]
fn py_region_metadata(region: &PyCandidateRegion) -> PyResult<PyRegionMetadata> {
    Ok(PyRegionMetadata {
        inner: dynamic(region)?.export_metadata(),
    })
}

/// Require frozen native dynamic geometry for provider-specific operations.
fn dynamic(region: &PyCandidateRegion) -> PyResult<&DynamicRegion> {
    region.inner.as_dynamic().ok_or_else(|| {
        PyTypeError::new_err("this operation requires a dynamic or analytical region")
    })
}

/// Immutable detached native cut tied to its exact frozen provider origin.
#[pyclass(name = "DynamicRegionCut", frozen, unsendable, module = "designoptrs")]
struct PyDynamicRegionCut {
    inner: DynamicRegionCut,
}
#[pymethods]
impl PyDynamicRegionCut {
    /// Return copied data-only proposal metadata. Executable or opaque Python cut handles are never retained.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, self.inner.metadata())
    }
    /// Return the process-local source identity; it is not a portable geometry equality proof.
    #[getter]
    fn source_snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, &self.inner.source_snapshot())
    }
    /// Return copied provider descriptor data, retaining arbitrary implementation and configuration strings exactly.
    #[getter]
    fn descriptor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, self.inner.descriptor())
    }
}

/// Generate detached native custom cuts and actual sample removal masks using the declared provider.
#[pyfunction(signature = (region, samples, target, keep, *, geometry_work=None))]
fn dynamic_trimming_candidates<'py>(
    py: Python<'py>,
    region: &PyCandidateRegion,
    samples: RealArray2,
    #[pyo3(from_py_with = checked_extract)] target: usize,
    keep: BooleanArray1,
    geometry_work: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    let result = finish(
        dynamic(region)?.propose_trimming(
            samples.as_array(),
            target,
            keep.0.view(),
            &geometry_options(geometry_work)?,
        ),
        &[&region.inner],
    )?;
    let output = PyList::empty(py);
    for proposal in result {
        let RegionCut::Dynamic(cut) = proposal.cut else {
            return Err(PyTypeError::new_err(
                "native dynamic provider returned a non-dynamic cut",
            ));
        };
        let item = PyDict::new(py);
        item.set_item("removal", proposal.removal.into_pyarray(py))?;
        item.set_item("cut", PyDynamicRegionCut { inner: cut })?;
        output.append(item)?;
    }
    Ok(output)
}

/// Apply selected native custom cuts together on detached state, retaining authoritative rule-based geometry.
#[pyfunction(signature = (region, samples, retained, cuts, *, trial=false, geometry_work=None))]
fn apply_dynamic_trimmings(
    region: &PyCandidateRegion,
    samples: RealArray2,
    retained: BooleanArray1,
    cuts: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = checked_extract)] trial: bool,
    geometry_work: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyCandidateRegion> {
    let cuts = cuts
        .try_iter()?
        .map(|value| {
            Ok(value?
                .extract::<PyRef<'_, PyDynamicRegionCut>>()?
                .inner
                .clone())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let result = finish(
        dynamic(region)?.apply_trimmings(
            samples.as_array(),
            retained.0.view(),
            &cuts,
            trial,
            &geometry_options(geometry_work)?,
        ),
        &[&region.inner],
    )?;
    Ok(PyCandidateRegion {
        inner: Region::Dynamic(result),
    })
}

/// Return the declared provider's explicit whole-set containment proof and optional actual work evidence.
#[pyfunction(signature = (region, container, *, geometry_work=None))]
fn dynamic_subset_evidence(
    py: Python<'_>,
    region: &PyCandidateRegion,
    container: &PyCandidateRegion,
    geometry_work: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let result = finish(
        dynamic(region)?
            .geometry_subset_evidence(&container.inner, &geometry_options(geometry_work)?),
        &[&region.inner, &container.inner],
    )?;
    to_python(py, &result)
}

/// Initialize a separate frozen custom region from a contained local box under the provider's actual mathematical rule.
#[pyfunction(signature = (region, initial, *, geometry_work=None))]
fn initialize_dynamic_region(
    region: &PyCandidateRegion,
    initial: &PyDesignBox,
    geometry_work: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyCandidateRegion> {
    let result = finish(
        dynamic(region)?.initialize_from_box(&initial.inner, &geometry_options(geometry_work)?),
        &[&region.inner],
    )?;
    Ok(PyCandidateRegion {
        inner: Region::Dynamic(result),
    })
}

/// Attach freshly classified copied evidence without changing native frozen custom geometry.
#[pyfunction(signature = (region, samples))]
fn dynamic_region_with_evidence(
    region: &PyCandidateRegion,
    samples: RealArray2,
) -> PyResult<PyCandidateRegion> {
    let result = finish(
        dynamic(region)?.with_evidence(samples.as_array()),
        &[&region.inner],
    )?;
    Ok(PyCandidateRegion {
        inner: Region::Dynamic(result),
    })
}

/// Register complete frozen provider, analytical, metadata, explicit restoration, and detached-cut workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRegionMetadata>()?;
    module.add_class::<PyRegionRegistry>()?;
    module.add_class::<PyDynamicRegionCut>()?;
    module.add_function(wrap_pyfunction!(py_dynamic_region, module)?)?;
    module.add_function(wrap_pyfunction!(py_analytical_region, module)?)?;
    module.add_function(wrap_pyfunction!(py_region_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(dynamic_trimming_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(apply_dynamic_trimmings, module)?)?;
    module.add_function(wrap_pyfunction!(dynamic_subset_evidence, module)?)?;
    module.add_function(wrap_pyfunction!(initialize_dynamic_region, module)?)?;
    module.add_function(wrap_pyfunction!(dynamic_region_with_evidence, module)?)?;
    Ok(())
}
