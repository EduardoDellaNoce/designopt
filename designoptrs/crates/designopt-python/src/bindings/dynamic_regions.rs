//! Dynamic regions defined by Python providers or analytical scores, their metadata, and their custom cuts.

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

/// Return one required field of a provider reply; a missing field is an error, not a default value.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("region provider result requires {name}")))
}

/// Raise `ValueError` for a reply field outside `allowed`.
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

/// Keep the Python exception in the error slot and return a native callback failure.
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

/// Copy finite JSON-compatible descriptor or cut metadata; numerical arrays do not use this conversion.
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

/// Parse a region descriptor: the implementation metadata and the restoration policy (metadata only, or
/// through a registry).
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

/// Parse the Boolean capabilities of a provider; an omitted capability is unavailable.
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

/// Parse the optional finite evidence rows of a region; the native code checks the shapes and the alignment.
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

/// Parse a provider configuration snapshot, with optional certified membership bounds and the dependency
/// revision.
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

/// Copy a snapshot to a dict, with its boxes as `DesignBox` objects.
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

/// Return an independent copy of a provider through its snapshot callback.
///
/// Returning the same object raises an error.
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

/// A Python region provider. Each native query works on a detached copy; the copies share only the error slot.
///
/// `immutable` declares that the provider never changes its own state; a working copy then shares the same
/// Python object, and no snapshot call runs.
///
/// A native region must be able to cross threads, so the provider is `Send + Sync`: it holds `Py` handles and
/// a mutex-guarded error slot. Its Python callbacks run only on `owner`, the thread that created it. A query
/// from another thread fails with a callback failure and runs no Python code. Without this check, a worker
/// thread could wait for the interpreter while the owner thread waits for the worker.
struct PythonRegionProvider {
    provider: Py<PyAny>,
    clone: Option<Py<PyAny>>,
    immutable: bool,
    errors: ErrorSlot,
    owner: ThreadId,
}
impl PythonRegionProvider {
    /// Wrap a provider that a provider method returned, with the same snapshot callback, declaration, and
    /// error slot.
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
    /// Call one Python provider method and copy its output.
    ///
    /// Outside the owner thread, fail without a Python call.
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

/// The geometry status names that a provider can report, matched under the rule of
/// `designopt_core::choice_names`.
const PROVIDER_GEOMETRY_STATUS_NAMES: &[&str] = &[
    "work-limit",
    "degenerate",
    "arithmetic-unavailable",
    "hull-consistency",
    "capability-unavailable",
    "membership-tolerance",
];

/// Parse the optional failure status of a provider reply.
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

/// Parse the optional work counts of a provider; a missing field stays None, not zero.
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

/// The sampling termination names of a provider, matched under the rule of `designopt_core::choice_names`.
const SAMPLING_TERMINATION_NAMES: &[&str] = &[
    "complete",
    "proposal-limit",
    "batch-limit",
    "no-seed",
    "direction-limit",
];

/// Parse the sampling report of a provider: samples, counts, termination, and optional history.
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

/// Parse the measure report of a provider; an absent count or exact-hit record stays absent.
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

/// The data-only state of a custom cut; it holds JSON-compatible data and no Python object.
#[derive(Clone)]
struct DataCut(Value);
impl DynamicCutPayload for DataCut {
    /// Copy the cut state.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        Ok(Box::new(self.clone()))
    }
    /// Return the payload for a type check.
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl DynamicRegionProvider for PythonRegionProvider {
    /// Copy the provider through `clone_region_snapshot` or the snapshot callback.
    ///
    /// An immutable provider is shared.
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
    /// Call `config_snapshot()` and check the returned configuration.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        self.invoke("config_snapshot", |_, provider| {
            snapshot(&provider.call_method0("config_snapshot")?)
        })
    }
    /// Call `classify(samples)` and copy the Boolean labels and real ranking scores.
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
    /// Call `sample(count, seed, options)` with a seed from the native stream, and parse the report.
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
    /// Call `exact_measure(policy)`; it returns a real measure or None, and the native code checks the domain.
    fn exact_measure(&mut self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        self.invoke("exact_measure", |py, provider| {
            checked_extract(&provider.call_method1("exact_measure", (to_python(py, policy)?,))?)
        })
    }
    /// Call `measure(options, policy)` and parse the measure report.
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
    /// Call `initialize_from_box(...)` with a copy of the box; the native code checks the new region.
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
    /// Call `expanded(rate, policy)` on a detached copy.
    ///
    /// The native code freezes the result and checks containment.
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
    /// Call `propose_trimming(...)` and copy each proposed cut with its removal mask and data-only state.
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
    /// Call `apply_trimmings(...)` with the selected cuts and return the trial or final region.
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
    /// Call `geometry_change(...)`; the provider defines the change measure, separate from the native metrics.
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
    /// Call `geometry_subset_evidence(...)` and copy the containment proof and optional work.
    ///
    /// Samples are not a proof.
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

/// The Python score callback of an analytical region, with the thread rule of [`PythonRegionProvider`].
///
/// The snapshot operation detaches mutable models and closure captures; a score declared immutable shares its
/// Python object between working copies.
struct PythonAnalyticalScore {
    callback: Py<PyAny>,
    clone: Option<Py<PyAny>>,
    immutable: bool,
    errors: ErrorSlot,
    owner: ThreadId,
}
impl AnalyticalScoreProvider for PythonAnalyticalScore {
    /// Copy the score through its snapshot operation, or share it when declared immutable.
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
    /// Call `score(samples)` and copy the real scores; the native analytical region derives the labels.
    ///
    /// The score must be an integer or real array; Boolean, complex, string, and object values are rejected.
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

/// A native analytical region with an error slot, so a score exception can be raised after the call.
///
/// The inner region is frozen; its callbacks run only on its own detached working copies.
struct AnalyticalForwarder {
    inner: DynamicRegion,
    errors: ErrorSlot,
}
impl DynamicRegionProvider for AnalyticalForwarder {
    /// Share the frozen inner region; it detaches the callback state before each query.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(Self {
            inner: self.inner.clone(),
            errors: Arc::clone(&self.errors),
        }))
    }
    /// Return the snapshot of the inner region.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        Ok(self.inner.snapshot().clone())
    }
    /// Forward to the inner region.
    fn score_is_unavailable(&self) -> bool {
        self.inner.score_is_unavailable()
    }
    /// Forward to the inner region.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.inner.classify(samples)
    }
}

/// Return the first kept Python exception of the dynamic regions, without a provider call.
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

/// Map a region result: a kept Python callback exception first, else the native error.
pub(super) fn finish<T>(result: RegionResult<T>, regions: &[&Region]) -> PyResult<T> {
    if let Some(error) = take_region_error(regions.iter().copied()) {
        return Err(error);
    }
    result.map_err(region_error)
}

/// Map a workflow result: a kept Python callback exception of the regions first, else the native error.
pub(super) fn finish_native<T>(
    result: designopt_core::Result<T>,
    regions: &[Region],
) -> PyResult<T> {
    if let Some(error) = take_region_error(regions) {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Raise `ValueError` for a snapshot callback with `immutable=True`, because the declaration replaces every
/// snapshot.
fn immutable_without_snapshot(immutable: bool, snapshot: &Option<Py<PyAny>>) -> PyResult<()> {
    if immutable && snapshot.is_some() {
        return Err(PyValueError::new_err(
            "an immutable provider shares one object, so it accepts no snapshot callback",
        ));
    }
    Ok(())
}

/// Create a region whose geometry a Python provider object defines, and freeze it.
///
/// The provider implements `config_snapshot()` and `classify(samples)`, and optionally `sample`,
/// `exact_measure`, `measure`, `initialize_from_box`, `expanded`, `propose_trimming`, `apply_trimmings`,
/// `geometry_change`, and `geometry_subset_evidence`. The metadata alone does not define the membership of
/// unsampled designs. Each query works on a detached copy of the provider, made by
/// `provider.clone_region_snapshot()` or by `snapshot(provider)`. The provider callbacks run only on the
/// creating thread; a query from another thread fails without a Python call.
///
/// `immutable=True` declares that the provider, and every provider it returns, never changes its state; each
/// query then uses the same object without a snapshot call. A provider that breaks this declaration can
/// change the frozen geometry. `immutable=True` with `snapshot` raises `ValueError`.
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

/// Create a frozen region of the designs in `domain` whose score is nonpositive.
///
/// `score(samples)` returns one real score per row; None accepts every point before the box intersection.
/// `sampling_bounds` is the proposal box, clipped to `domain`; None uses `domain`. With
/// `consider_sampling_box=True` (default) the region is intersected with the proposal box; without the
/// intersection, accepted rows can lie outside `domain`. The region supports classification and proposal-box
/// rejection sampling only. `descriptor` names the implementation for the metadata. `snapshot` and
/// `immutable` act on the score callback as in `dynamic_region`; a `snapshot` without `score` raises
/// `ValueError`.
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

/// Data-only metadata of a dynamic region; it holds no provider code and does not promise portable restoration.
#[pyclass(name = "RegionMetadata", frozen, module = "designoptrs")]
struct PyRegionMetadata {
    inner: DynamicRegionExport,
}
#[pymethods]
impl PyRegionMetadata {
    /// Parse JSON metadata.
    ///
    /// This imports no module and runs no restore callback. Invalid data raises `ValueError`.
    #[staticmethod]
    fn from_json(metadata: &str) -> PyResult<Self> {
        Ok(Self {
            inner: DynamicRegionExport::from_json(metadata).map_err(region_error)?,
        })
    }
    /// Encode the metadata as JSON; provider code and captured state are not part of it.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|error| PyValueError::new_err(error.to_string()))
    }
    /// Return a copy of the configuration snapshot, with `DesignBox` objects and copied evidence arrays.
    #[getter]
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        snapshot_to_python(py, self.inner.snapshot())
    }
    /// Return a copy of all metadata fields, with the executable and portable-restoration flags (both False).
    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = to_python(py, &self.inner)?
            .into_bound(py)
            .cast_into::<PyDict>()?;
        output.set_item("snapshot", snapshot_to_python(py, self.inner.snapshot())?)?;
        Ok(output)
    }
}

/// A registry of restore callbacks for `RegionMetadata`; a metadata name never imports or runs code by itself.
#[pyclass(name = "RegionRegistry", unsendable, module = "designoptrs")]
struct PyRegionRegistry {
    inner: RegionRegistry,
    errors: ErrorSlot,
}
#[pymethods]
impl PyRegionRegistry {
    /// Create an empty registry; a restore succeeds only after a matching entry is registered.
    #[new]
    fn new() -> Self {
        Self {
            inner: RegionRegistry::new(),
            errors: ErrorSlot::default(),
        }
    }
    /// Register `restore(snapshot)` for a descriptor `key` and `version`.
    ///
    /// It returns a provider for `dynamic_region`.
    ///
    /// `snapshot` and `immutable` apply to the restored providers as in `dynamic_region`.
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
    /// Restore a region through the entry of the matching key and version.
    ///
    /// The configuration snapshot of the restored provider must equal the snapshot of `metadata`.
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

/// Return the `RegionMetadata` of a dynamic region; provider code and captured state are not exported.
#[pyfunction(name = "region_metadata")]
fn py_region_metadata(region: &PyCandidateRegion) -> PyResult<PyRegionMetadata> {
    Ok(PyRegionMetadata {
        inner: dynamic(region)?.export_metadata(),
    })
}

/// Return the dynamic region of `region`, or raise an error for another region kind.
fn dynamic(region: &PyCandidateRegion) -> PyResult<&DynamicRegion> {
    region.inner.as_dynamic().ok_or_else(|| {
        PyTypeError::new_err("this operation requires a dynamic or analytical region")
    })
}

/// A custom cut that a dynamic region proposed; it applies only to the region that proposed it.
#[pyclass(name = "DynamicRegionCut", frozen, unsendable, module = "designoptrs")]
struct PyDynamicRegionCut {
    inner: DynamicRegionCut,
}
#[pymethods]
impl PyDynamicRegionCut {
    /// Return a copy of the data-only cut metadata.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, self.inner.metadata())
    }
    /// Return the identity of the source region in this process; it does not prove equal geometry elsewhere.
    #[getter]
    fn source_snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, &self.inner.source_snapshot())
    }
    /// Return a copy of the provider descriptor.
    #[getter]
    fn descriptor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, self.inner.descriptor())
    }
}

/// Return the custom cuts that the provider proposes, each with its sample removal mask.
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

/// Apply selected custom cuts together and return the new region; `trial=True` returns a trial region.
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

/// Return the provider's proof that `region` lies inside `container`, with optional work counts.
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

/// Return a new frozen region that the provider initializes from the box `initial`.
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

/// Return a copy of the region with `samples` classified and attached as evidence.
///
/// The geometry does not change.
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

/// Register the dynamic region bindings.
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
