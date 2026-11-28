//! Frozen host-defined regions. Providers are records of explicit owner-thread callbacks.
//!
//! Each detached provider must return a new record from clone_region_snapshot.
//! A provider declared stateless skips that call: its working copies share the same callbacks.
//! The provider author must detach semantic captures. Native snapshots validate every returned rule.
//!
//! Threads: the host state of a provider (its record, callbacks, and error latch) stays in an
//! `OwnerThreadCell` on the thread that created it. The provider itself then holds no host value,
//! so a frozen region can cross threads, as `DynamicRegionProvider` requires. Every host callback
//! still runs only on the owner thread. A query on another thread returns a `CallbackFailure`
//! that names the owner thread, and it runs no host code.

use super::regions::{geometry_options, region, region_error, region_value};
use super::shared::*;
use crate::host::OwnerThreadCell;
use crate::ops::evidence::{array_value, to_value};
use crate::*;
use designopt_regions::*;
use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::RngCore;
use serde_json::Value as Json;
use std::any::Any;
use std::rc::Rc;
use std::sync::Arc;

/// Reject undeclared protocol fields before parsing independent typed evidence.
pub(super) fn fields(value: &Value, allowed: &[&str]) -> BridgeResult<()> {
    for (key, _) in value.as_record()? {
        if !allowed.contains(&key.as_str()) {
            return Err(BridgeError::invalid(format!(
                "unknown region provider field: {key}"
            )));
        }
    }
    Ok(())
}
/// Copy finite data-only metadata. Numerical evidence never enters this JSON-compatible conversion.
fn metadata(value: &Value) -> BridgeResult<Json> {
    Ok(match value {
        Value::None => Json::Null,
        Value::Bool(value) => Json::Bool(*value),
        Value::Int(value) => Json::Number((*value).into()),
        Value::UInt(value) => Json::Number((*value).into()),
        Value::Real(value) => Json::Number(
            serde_json::Number::from_f64(*value)
                .ok_or_else(|| BridgeError::invalid("metadata must contain finite real values"))?,
        ),
        Value::Text(value) => Json::String(value.clone()),
        Value::List(values) => {
            Json::Array(values.iter().map(metadata).collect::<BridgeResult<_>>()?)
        }
        Value::Record(values) => Json::Object(
            values
                .iter()
                .map(|(key, value)| Ok((key.clone(), metadata(value)?)))
                .collect::<BridgeResult<_>>()?,
        ),
        _ => {
            return Err(BridgeError::type_error(
                "region metadata accepts data-only records, lists, and scalars",
            ));
        }
    })
}
/// Parse implementation metadata and explicit restoration dependency without executing metadata names.
fn descriptor(value: &Value) -> BridgeResult<RegionDescriptor> {
    fields(
        value,
        &[
            "implementation",
            "schema_version",
            "configuration",
            "restore",
        ],
    )?;
    let mut output = RegionDescriptor::new(
        required(value, "implementation")?.as_text()?,
        read::<u32>(required(value, "schema_version")?)?,
        metadata(required(value, "configuration")?)?,
    )
    .map_err(region_error)?;
    if let Some(restore) = value.field("restore")? {
        fields(restore, &["kind", "key", "version"])?;
        let policy = match designopt_core::choice!(
            required(restore, "kind")?.as_text()?,
            ["metadata-only", "requires-registry"]
        ) {
            Some("metadata-only") => {
                if restore.as_record()?.len() != 1 {
                    return Err(BridgeError::invalid(
                        "metadata-only restore accepts only kind",
                    ));
                }
                RegionRestorePolicy::MetadataOnly
            }
            Some("requires-registry") => RegionRestorePolicy::RequiresRegistry {
                key: read(required(restore, "key")?)?,
                version: read(required(restore, "version")?)?,
            },
            _ => {
                return Err(BridgeError::invalid(
                    "restore kind must be metadata-only or requires-registry",
                ));
            }
        };
        output = output.with_restore_policy(policy).map_err(region_error)?;
    }
    Ok(output)
}
/// Parse strict Boolean capabilities. Omitted declarations stay natively unavailable.
fn capabilities(value: &Value) -> BridgeResult<RegionCapabilities> {
    let mut output = RegionCapabilities::default();
    for (key, value) in value.as_record()? {
        match key.as_str() {
            "sampling" => output.sampling = read(value)?,
            "rejection_sampling" => output.rejection_sampling = read(value)?,
            "exact_measure" => output.exact_measure = read(value)?,
            "measure" => output.measure = read(value)?,
            "initialize" => output.initialize = read(value)?,
            "growth" => output.growth = read(value)?,
            "trimming" => output.trimming = read(value)?,
            "geometry_change" => output.geometry_change = read(value)?,
            "containment" => output.containment = read(value)?,
            "exact_proposal_masks" => output.exact_proposal_masks = read(value)?,
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown region capability: {name}"
                )));
            }
        }
    }
    Ok(output)
}
/// Copy optional finite evidence through the native checked definition constructors.
fn definition(value: &Value) -> BridgeResult<Option<RegionDefinition>> {
    if matches!(value, Value::None) {
        return Ok(None);
    }
    fields(value, &["samples", "is_inside", "is_shape"])?;
    let mut output = RegionDefinition::new(
        matrix(required(value, "samples")?)?,
        read(required(value, "is_inside")?)?,
    )
    .map_err(region_error)?;
    if let Some(shape) = value.field("is_shape")? {
        output = output.with_shape_mask(read(shape)?).map_err(region_error)?;
    }
    Ok(Some(output))
}
/// Parse a frozen native snapshot. A proposal box does not become a membership certificate.
fn snapshot(value: &Value) -> BridgeResult<DynamicRegionSnapshot> {
    fields(
        value,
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
    let certificate = required(value, "membership_box")?;
    let membership = if matches!(certificate, Value::None) {
        None
    } else {
        Some(design_box(certificate)?)
    };
    let mut output = DynamicRegionSnapshot::new(
        descriptor(required(value, "descriptor")?)?,
        design_box(required(value, "bounds")?)?,
        design_box(required(value, "sampling_box")?)?,
        membership,
        value
            .field("definition")?
            .map(definition)
            .transpose()?
            .flatten(),
        capabilities(required(value, "capabilities")?)?,
    )
    .map_err(region_error)?;
    if let Some(key) = value
        .field("complete_dependency_key")?
        .filter(|value| !matches!(value, Value::None))
    {
        output = output
            .with_complete_dependency_key(key.as_text()?)
            .map_err(region_error)?;
    }
    Ok(output)
}
/// Copy snapshot fields and replace boxes with canonical checked native core objects.
fn snapshot_value(value: &DynamicRegionSnapshot) -> BridgeResult<Value> {
    let mut output = to_value(value)?;
    set(&mut output, "bounds", box_value(value.bounds()))?;
    set(&mut output, "sampling_box", box_value(value.sampling_box()))?;
    set(
        &mut output,
        "membership_box",
        value.membership_box().map(box_value).unwrap_or(Value::None),
    )?;
    Ok(output)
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

/// Parse explicit optional geometry status. None remains unavailable status evidence.
pub(super) fn status(value: &Value) -> BridgeResult<Option<GeometryStatus>> {
    if matches!(value, Value::None) {
        return Ok(None);
    }
    Ok(Some(
        match designopt_core::choice!(value.as_text()?, PROVIDER_GEOMETRY_STATUS_NAMES) {
            Some("work-limit") => GeometryStatus::WorkLimit,
            Some("degenerate") => GeometryStatus::Degenerate,
            Some("arithmetic-unavailable") => GeometryStatus::ArithmeticUnavailable,
            Some("hull-consistency") => GeometryStatus::HullConsistency,
            Some("capability-unavailable") => GeometryStatus::CapabilityUnavailable,
            Some("membership-tolerance") => GeometryStatus::MembershipTolerance,
            _ => {
                return Err(BridgeError::invalid(
                    designopt_core::choice_names::unknown_choice(
                        "provider geometry status",
                        value.as_text()?,
                        PROVIDER_GEOMETRY_STATUS_NAMES,
                    ),
                ));
            }
        },
    ))
}
/// Parse optional actual provider work. Unreported counters remain None.
pub(super) fn work(value: &Value) -> BridgeResult<Option<DynamicWorkEvidence>> {
    if matches!(value, Value::None) {
        return Ok(None);
    }
    let mut output = DynamicWorkEvidence::default();
    for (key, value) in value.as_record()? {
        match key.as_str() {
            "geometry_cells" => output.geometry_cells = read(value)?,
            "candidates" => output.candidates = read(value)?,
            "membership_evaluations" => output.membership_evaluations = read(value)?,
            "callback_calls" => output.callback_calls = read(value)?,
            "elapsed_seconds" => output.elapsed_seconds = read(value)?,
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown provider work field: {name}"
                )));
            }
        }
    }
    Ok(Some(output))
}
/// Canonical names of `provider sampling termination`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const PROVIDER_SAMPLING_TERMINATION_NAMES: &[&str] = &[
    "complete",
    "proposal-limit",
    "batch-limit",
    "no-seed",
    "direction-limit",
];

/// Copy a complete sampler report without estimating counts or inventing completion.
fn sampling_result(value: &Value) -> BridgeResult<RegionSamplingResult> {
    fields(
        value,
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
    let history = required(value, "history")?;
    let history = if matches!(history, Value::None) {
        None
    } else {
        Some(
            history
                .as_list()?
                .iter()
                .map(|item| {
                    fields(item, &["accepted", "proposals", "batches"])?;
                    Ok(RegionSamplingRecord {
                        accepted: read(required(item, "accepted")?)?,
                        proposals: read(required(item, "proposals")?)?,
                        batches: read(required(item, "batches")?)?,
                    })
                })
                .collect::<BridgeResult<_>>()?,
        )
    };
    Ok(RegionSamplingResult {
        samples: matrix(required(value, "samples")?)?,
        padding_samples: matrix(required(value, "padding_samples")?)?,
        requested: read(required(value, "requested")?)?,
        attempted_count: read(required(value, "attempted_count")?)?,
        batches: read(required(value, "batches")?)?,
        direction_draws: read(required(value, "direction_draws")?)?,
        termination: match designopt_core::choice!(
            required(value, "termination")?.as_text()?,
            PROVIDER_SAMPLING_TERMINATION_NAMES
        ) {
            Some("complete") => RegionSamplingTermination::Complete,
            Some("proposal-limit") => RegionSamplingTermination::ProposalLimit,
            Some("batch-limit") => RegionSamplingTermination::BatchLimit,
            Some("no-seed") => RegionSamplingTermination::NoSeed,
            Some("direction-limit") => RegionSamplingTermination::DirectionLimit,
            _ => {
                return Err(BridgeError::invalid(
                    designopt_core::choice_names::unknown_choice(
                        "provider sampling termination",
                        required(value, "termination")?.as_text()?,
                        PROVIDER_SAMPLING_TERMINATION_NAMES,
                    ),
                ));
            }
        },
        history,
        elapsed_seconds: read(required(value, "elapsed_seconds")?)?,
    })
}
/// Copy a complete measure report. Exact-hit counts and unavailable intervals remain distinct.
fn measure_result(value: &Value) -> BridgeResult<MeasureEstimate> {
    fields(
        value,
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
        value: read(required(value, "value")?)?,
        sample_count: read(required(value, "sample_count")?)?,
        evaluations: read(required(value, "evaluations")?)?,
        seed: read(required(value, "seed")?)?,
        standard_error: read(required(value, "standard_error")?)?,
        exact: read(required(value, "exact")?)?,
        inside_count: read(required(value, "inside_count")?)?,
        confidence_level: read(required(value, "confidence_level")?)?,
        fraction_interval: read(required(value, "fraction_interval")?)?,
        measure_interval: read(required(value, "measure_interval")?)?,
        cache_hit: read(required(value, "cache_hit")?)?,
        // `DynamicRegion::measure` replaces this placeholder with the requested batch size.
        evaluation_batch_size: None,
    })
}
/// Preserve callback failure operation metadata while the operation latch retains the original host error.
fn callback_error(slot: &LatchSlot, operation: &str, error: BridgeError) -> RegionError {
    super::error_details::region_callback(slot, operation, error)
}
/// Report host state that is used outside its owner thread as a failure of `operation`.
/// The error latch lives on the owner thread too, so this failure records no latch evidence.
fn owner_thread_error(operation: &str, error: BridgeError) -> RegionError {
    RegionError::CallbackFailure {
        operation: operation.into(),
        message: error.message,
    }
}
/// Detached data-only custom cut payload. Numerical masks are stored separately by native code.
#[derive(Clone)]
struct DataCut(Json);
impl DynamicCutPayload for DataCut {
    /// Copy immutable cut data for independent native trimming trials.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        Ok(Box::new(self.clone()))
    }
    /// Supply checked payload type inspection without an unchecked cast.
    fn as_any(&self) -> &dyn Any {
        self
    }
}
/// Host state of one provider: its callback record, the optional external snapshot callback,
/// and the observational error latch. It stays on its owner thread inside an `OwnerThreadCell`.
struct HostProviderState {
    provider: Value,
    clone: Option<CallbackRef>,
    slot: LatchSlot,
}
/// Native custom provider adapter. Callback records replace Python's duck-typed provider holder.
///
/// `stateless` is the provider author's promise that no callback keeps mutable state between calls.
/// Then a working copy shares the same host state and needs no snapshot host call.
/// The host state lives on its owner thread, so this adapter is `Send + Sync`; see the module notes.
struct HostProvider {
    host: Arc<OwnerThreadCell<HostProviderState>>,
    stateless: bool,
}
impl HostProvider {
    /// Keep new host state on the current thread and return its adapter.
    fn new(state: HostProviderState, stateless: bool) -> Self {
        Self {
            host: Arc::new(OwnerThreadCell::new(state)),
            stateless,
        }
    }
    /// Return the host state on its owner thread, or a callback failure of `operation` elsewhere.
    fn state(&self, operation: &str) -> RegionResult<Rc<HostProviderState>> {
        self.host
            .get()
            .map_err(|error| owner_thread_error(operation, error))
    }
    /// Record a parse or host failure of `operation` in the error latch of the owner thread.
    fn error(&self, operation: &str, error: BridgeError) -> RegionError {
        match self.host.get() {
            Ok(state) => callback_error(&state.slot, operation, error),
            Err(wrong_thread) => owner_thread_error(operation, wrong_thread),
        }
    }
    /// Invoke exactly one named owner-thread callback and copy its output.
    fn invoke(&self, name: &str, values: Vec<Value>) -> RegionResult<Value> {
        let state = self.state(name)?;
        let output = (|| {
            let callback = required(&state.provider, name)?.as_callback()?;
            state.slot.invoke(callback, values)
        })();
        output.map_err(|error| callback_error(&state.slot, name, error))
    }
    /// Wrap returned detached provider callbacks with the unchanged explicit clone protocol.
    fn returned(&self, provider: Value) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        let state = self.state("returned_provider")?;
        provider
            .as_record()
            .map_err(|e| callback_error(&state.slot, "returned_provider", e))?;
        Ok(Box::new(Self::new(
            HostProviderState {
                provider,
                clone: state.clone.clone(),
                slot: state.slot.clone(),
            },
            self.stateless,
        )))
    }
}
impl DynamicRegionProvider for HostProvider {
    /// Detach every mutable semantic capture through the explicit host snapshot callback.
    /// A provider declared stateless has no mutable capture to detach. Its copy shares the same
    /// host state, so native queries make one host call less per working copy.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        if self.stateless {
            return Ok(Box::new(Self {
                host: Arc::clone(&self.host),
                stateless: true,
            }));
        }
        let state = self.state("clone_region_snapshot")?;
        let output = if let Some(callback) = &state.clone {
            state
                .slot
                .invoke(callback, vec![state.provider.clone()])
                .map_err(|e| callback_error(&state.slot, "clone_region_snapshot", e))?
        } else {
            self.invoke("clone_region_snapshot", Vec::new())?
        };
        self.returned(output)
    }
    /// Copy and validate native configuration before a provider becomes frozen.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        snapshot(&self.invoke("config_snapshot", Vec::new())?)
            .map_err(|e| self.error("config_snapshot", e))
    }
    /// Copy finite query rows and require aligned actual Boolean labels and real scores.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let value = self.invoke("classify", vec![array_value(&samples)])?;
        let parsed = (|| {
            fields(&value, &["is_inside", "score"])?;
            Ok(RegionClassification {
                is_inside: read(required(&value, "is_inside")?)?,
                score: vector(required(&value, "score")?)?,
            })
        })();
        parsed.map_err(|e| self.error("classify", e))
    }
    /// Pass a native-derived independent seed and preserve the provider's actual sampler evidence.
    fn sample(
        &mut self,
        count: usize,
        rng: &mut dyn RngCore,
        options: &RegionSamplingOptions,
    ) -> RegionResult<RegionSamplingResult> {
        let values = vec![
            Value::UInt(count as u64),
            Value::UInt(rng.next_u64()),
            to_value(options).map_err(|e| self.error("sample", e))?,
        ];
        sampling_result(&self.invoke("sample", values)?).map_err(|e| self.error("sample", e))
    }
    /// Query strict optional exact measure; native code validates its ambient domain.
    fn exact_measure(&mut self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        read(&self.invoke(
            "exact_measure",
            vec![to_value(policy).map_err(|e| self.error("exact_measure", e))?],
        )?)
        .map_err(|e| self.error("exact_measure", e))
    }
    /// Preserve complete native measure controls and provider counts.
    fn measure(
        &mut self,
        options: &MeasureOptions,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<MeasureEstimate> {
        measure_result(&self.invoke(
            "measure",
            vec![
                to_value(options).map_err(|e| self.error("measure", e))?,
                to_value(policy).map_err(|e| self.error("measure", e))?,
            ],
        )?)
        .map_err(|e| self.error("measure", e))
    }
    /// Initialize the actual provider rule from a copied canonical native box.
    fn initialize_from_box(
        &mut self,
        initial: &designopt_core::DesignBox,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.returned(self.invoke(
            "initialize_from_box",
            vec![
                box_value(initial),
                to_value(policy).map_err(|e| self.error("initialize_from_box", e))?,
            ],
        )?)
    }
    /// Return actual grown provider state for native freezing and containment checks.
    fn expanded(
        &mut self,
        rate: f64,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.returned(self.invoke(
            "expanded",
            vec![
                Value::Real(rate),
                to_value(policy).map_err(|e| self.error("expanded", e))?,
            ],
        )?)
    }
    /// Preserve exact removal masks and independently owned metadata/payload data.
    fn propose_trimming(
        &mut self,
        samples: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        let value = self.invoke(
            "propose_trimming",
            vec![
                array_value(&samples),
                Value::UInt(target as u64),
                array_value(&keep),
                to_value(policy).map_err(|e| self.error("propose_trimming", e))?,
            ],
        )?;
        value
            .as_list()
            .map_err(|e| self.error("propose_trimming", e))?
            .iter()
            .map(|item| {
                let output = (|| {
                    fields(item, &["removal", "metadata", "payload"])?;
                    Ok(DynamicTrimmingProposal {
                        removal: read(required(item, "removal")?)?,
                        metadata: metadata(required(item, "metadata")?)?,
                        payload: Box::new(DataCut(metadata(required(item, "payload")?)?)),
                    })
                })();
                output.map_err(|e| self.error("propose_trimming", e))
            })
            .collect()
    }
    /// Apply detached cut payloads together and return actual trial or final provider geometry.
    fn apply_trimmings(
        &mut self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        payloads: &[Box<dyn DynamicCutPayload>],
        trial: bool,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        let payloads = payloads
            .iter()
            .map(|value| {
                value
                    .as_any()
                    .downcast_ref::<DataCut>()
                    .ok_or_else(|| RegionError::InvalidInput("foreign dynamic cut payload".into()))
                    .and_then(|data| {
                        to_value(&data.0).map_err(|e| self.error("apply_trimmings", e))
                    })
            })
            .collect::<RegionResult<Vec<_>>>()?;
        self.returned(self.invoke(
            "apply_trimmings",
            vec![
                array_value(&samples),
                array_value(&retained),
                Value::List(payloads),
                Value::Bool(trial),
                to_value(policy).map_err(|e| self.error("apply_trimmings", e))?,
            ],
        )?)
    }
    /// Keep whole-set provider change evidence separate from native geometry metrics.
    fn geometry_change(
        &mut self,
        current: &Region,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        let value = self.invoke(
            "geometry_change",
            vec![
                region_value(current.clone()),
                to_value(policy).map_err(|e| self.error("geometry_change", e))?,
            ],
        )?;
        let result = (|| {
            fields(
                &value,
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
                change: read(required(&value, "change")?)?,
                complete: read(required(&value, "complete")?)?,
                status: status(required(&value, "status")?)?,
                metric: read(required(&value, "metric")?)?,
                work: work(required(&value, "work")?)?,
                numerical_tolerance: read(required(&value, "numerical_tolerance")?)?,
            })
        })();
        result.map_err(|e| self.error("geometry_change", e))
    }
    /// Keep the provider's explicit containment proof. Sampled agreement never becomes a proof.
    fn geometry_subset_evidence(
        &mut self,
        container: &Region,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        let value = self.invoke(
            "geometry_subset_evidence",
            vec![
                region_value(container.clone()),
                to_value(policy).map_err(|e| self.error("geometry_subset_evidence", e))?,
            ],
        )?;
        let result = (|| {
            fields(
                &value,
                &["is_subset", "complete", "status", "method", "work"],
            )?;
            Ok(DynamicSubsetEvidence {
                is_subset: read(required(&value, "is_subset")?)?,
                complete: read(required(&value, "complete")?)?,
                status: status(required(&value, "status")?)?,
                method: read(required(&value, "method")?)?,
                work: work(required(&value, "work")?)?,
            })
        })();
        result.map_err(|e| self.error("geometry_subset_evidence", e))
    }
}
/// Host state of one analytical score: the score callback, its snapshot callback, and the error latch.
struct HostAnalyticalState {
    callback: CallbackRef,
    clone: CallbackRef,
    slot: LatchSlot,
}
/// Analytical callback with mandatory explicit detachment for mutable captured score state.
/// The host state stays on its owner thread, so this score is `Send + Sync`; see the module notes.
struct HostAnalytical {
    host: OwnerThreadCell<HostAnalyticalState>,
}
impl AnalyticalScoreProvider for HostAnalytical {
    /// Obtain an independent score callback before native analytical queries.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        let state = self
            .host
            .get()
            .map_err(|error| owner_thread_error("clone_region_snapshot", error))?;
        let value = state
            .slot
            .invoke(&state.clone, vec![Value::Callback(state.callback.clone())])
            .map_err(|e| callback_error(&state.slot, "clone_region_snapshot", e))?;
        let callback = value
            .as_callback()
            .map_err(|e| callback_error(&state.slot, "clone_region_snapshot", e))?
            .clone();
        if Arc::ptr_eq(&callback, &state.callback) {
            return Err(callback_error(
                &state.slot,
                "clone_region_snapshot",
                BridgeError::invalid(
                    "region snapshots must return a separate provider holder with detached mutable state",
                ),
            ));
        }
        Ok(Box::new(Self {
            host: OwnerThreadCell::new(HostAnalyticalState {
                callback,
                clone: state.clone.clone(),
                slot: state.slot.clone(),
            }),
        }))
    }
    /// Return real scores only. Native analytical geometry derives membership and validates NaN absence.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        let state = self
            .host
            .get()
            .map_err(|error| owner_thread_error("analytical_score", error))?;
        state
            .slot
            .invoke(&state.callback, vec![array_value(&samples)])
            .and_then(|value| vector(&value))
            .map_err(|e| callback_error(&state.slot, "analytical_score", e))
    }
}
/// Preserve access to observational callback state around native analytical geometry.
/// The error latch stays on its owner thread; clones share it through one reference count.
struct AnalyticalForwarder {
    inner: DynamicRegion,
    slot: Arc<OwnerThreadCell<LatchSlot>>,
}
impl DynamicRegionProvider for AnalyticalForwarder {
    /// Copy frozen native geometry; its inner provider detaches score state on each query.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(Self {
            inner: self.inner.clone(),
            slot: Arc::clone(&self.slot),
        }))
    }
    /// Return native analytical snapshot metadata without querying score state.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        Ok(self.inner.snapshot().clone())
    }
    /// Report the unavailable score of the native analytical region.
    fn score_is_unavailable(&self) -> bool {
        self.inner.score_is_unavailable()
    }
    /// Delegate all analytical membership mathematics to native code.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.inner.classify(samples)
    }
}
/// Activate only observational callback slots through native checked provider inspection.
/// A slot outside its owner thread stays inactive; the callbacks of that provider fail there anyway.
pub(super) fn scoped(region: &Region, context: &CallContext) -> Activation {
    let mut activation = Activation::default();
    if let Some(region) = region.as_dynamic() {
        if let Some(provider) = region.provider_as_any().downcast_ref::<HostProvider>()
            && let Ok(state) = provider.host.get()
        {
            activation.0.push(state.slot.scoped(&context.failure_latch));
        }
        if let Some(provider) = region
            .provider_as_any()
            .downcast_ref::<AnalyticalForwarder>()
            && let Ok(slot) = provider.slot.get()
        {
            activation.0.push(slot.scoped(&context.failure_latch));
        }
    }
    activation
}
/// Freeze a host callback-record provider using the same native snapshot and validation path as Python.
fn dynamic_region(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let provider = args.required("provider")?.clone();
    provider.as_record()?;
    let slot = LatchSlot::default();
    slot.activate(context);
    let state = HostProviderState {
        provider,
        clone: args
            .optional("snapshot")
            .map(|value| value.as_callback().cloned())
            .transpose()?,
        slot,
    };
    let stateless = args
        .optional("stateless")
        .map(Value::as_bool)
        .transpose()?
        .unwrap_or(false);
    Ok(region_value(Region::Dynamic(
        DynamicRegion::new(Box::new(HostProvider::new(state, stateless))).map_err(region_error)?,
    )))
}
/// Freeze native analytical membership with explicit score snapshot and optional proposal-box intersection.
fn analytical_region(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let slot = LatchSlot::default();
    slot.activate(context);
    let score = args.optional("score");
    let clone = args.optional("snapshot");
    if score.is_none() && clone.is_some() {
        return Err(BridgeError::invalid(
            "an analytical snapshot callback requires a score provider",
        ));
    }
    let score = if let Some(score) = score {
        Some(Box::new(HostAnalytical {
            host: OwnerThreadCell::new(HostAnalyticalState {
                callback: score.as_callback()?.clone(),
                clone: clone
                    .ok_or_else(|| {
                        BridgeError::invalid(
                            "analytical score requires an explicit snapshot callback",
                        )
                    })?
                    .as_callback()?
                    .clone(),
                slot: slot.clone(),
            }),
        }) as Box<dyn AnalyticalScoreProvider>)
    } else {
        None
    };
    let descriptor = args
        .optional("descriptor")
        .map(descriptor)
        .transpose()?
        .unwrap_or(
            RegionDescriptor::new("foreign.analytical", 1, Json::Object(Default::default()))
                .map_err(region_error)?,
        );
    let inner = designopt_regions::analytical_region(
        descriptor,
        design_box(args.required("domain")?)?,
        args.optional("sampling_bounds")
            .map(design_box)
            .transpose()?,
        default(args, "consider_sampling_box", true)?,
        score,
    )
    .map_err(region_error)?;
    Ok(region_value(Region::Dynamic(
        DynamicRegion::new(Box::new(AnalyticalForwarder {
            inner,
            slot: Arc::new(OwnerThreadCell::new(slot)),
        }))
        .map_err(region_error)?,
    )))
}
/// Require dynamic native geometry for provider-specific operations.
fn dynamic(region: &Region) -> BridgeResult<&DynamicRegion> {
    region.as_dynamic().ok_or_else(|| {
        BridgeError::type_error("this operation requires a dynamic or analytical region")
    })
}
/// Export checked frozen metadata without provider code or semantic captures.
fn region_metadata(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let region = region(args.required("region")?)?;
    Ok(Value::Object(ObjectCell::new(
        "RegionMetadata",
        dynamic(&region)?.export_metadata(),
    )))
}
/// Decode finite data-only metadata without file IO or restoration execution.
fn metadata_from_json(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "RegionMetadata",
        DynamicRegionExport::from_json(args.text("metadata")?).map_err(region_error)?,
    )))
}
/// Encode finite data-only metadata. This never exports callbacks.
fn metadata_json(
    object: &ObjectRef,
    _args: &Args,
    _context: &mut CallContext,
) -> BridgeResult<Value> {
    object.with::<DynamicRegionExport, _>(|value| {
        serde_json::to_string(value)
            .map(Value::Text)
            .map_err(|error| BridgeError::invalid(error.to_string()))
    })
}
/// Return copied snapshot data with canonical native box objects.
fn metadata_snapshot(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<DynamicRegionExport, _>(|value| snapshot_value(value.snapshot()))
}
/// Return complete export provenance and false executable/restoration flags.
fn metadata_data(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<DynamicRegionExport, _>(|value| {
        let mut output = to_value(value)?;
        set(&mut output, "snapshot", snapshot_value(value.snapshot())?)?;
        Ok(output)
    })
}
struct RegistryState {
    registry: RegionRegistry,
    slot: LatchSlot,
}
/// Construct an empty explicit native restoration registry.
fn registry_new(_args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "RegionRegistry",
        RegistryState {
            registry: RegionRegistry::new(),
            slot: LatchSlot::default(),
        },
    )))
}
/// Register a matching-key restoration callback. Native code validates exact snapshot agreement after restoration.
fn registry_register(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let restore = args.callback("restore")?.clone();
    let clone = args
        .optional("snapshot")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    object.with_mut::<RegistryState, _>(|state| {
        let _activation = state.slot.scoped(&context.failure_latch);
        let slot = state.slot.clone();
        state
            .registry
            .register(
                args.text("key")?,
                u32::try_from(args.unsigned("version")?)
                    .map_err(|_| BridgeError::invalid("version exceeds u32"))?,
                move |configuration| {
                    let provider = slot
                        .invoke(
                            &restore,
                            vec![
                                snapshot_value(configuration)
                                    .map_err(|e| callback_error(&slot, "registry_restore", e))?,
                            ],
                        )
                        .map_err(|e| callback_error(&slot, "registry_restore", e))?;
                    Ok(Box::new(HostProvider::new(
                        HostProviderState {
                            provider,
                            clone: clone.clone(),
                            slot: slot.clone(),
                        },
                        false,
                    )) as Box<dyn DynamicRegionProvider>)
                },
            )
            .map_err(region_error)?;
        Ok(Value::None)
    })
}
/// Restore only through an explicit matching registry entry, preserving native snapshot validation.
fn registry_restore(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let metadata: DynamicRegionExport = cloned(args.required("metadata")?)?;
    object.with_mut::<RegistryState, _>(|state| {
        let _activation = state.slot.scoped(&context.failure_latch);
        Ok(region_value(Region::Dynamic(
            state.registry.restore(&metadata).map_err(region_error)?,
        )))
    })
}
/// Generate dynamic proposals with opaque checked cut handles and actual Boolean removal masks.
fn trimming(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let keep: Array1<bool> = read(args.required("keep")?)?;
    args.object("region")?.with::<Region, _>(|region| {
        let _activation = scoped(region, context);
        let proposals = dynamic(region)?
            .propose_trimming(
                samples.view(),
                args.usize("target")?,
                keep.view(),
                &geometry_options(args.optional("geometry_work"))?,
            )
            .map_err(region_error)?;
        Ok(Value::List(
            proposals
                .into_iter()
                .map(|proposal| {
                    let RegionCut::Dynamic(cut) = proposal.cut else {
                        return Err(BridgeError::type_error(
                            "native dynamic provider returned a non-dynamic cut",
                        ));
                    };
                    Ok(Value::Record(vec![
                        ("removal".into(), to_value(&proposal.removal)?),
                        (
                            "cut".into(),
                            Value::Object(ObjectCell::new("DynamicRegionCut", cut)),
                        ),
                    ]))
                })
                .collect::<BridgeResult<_>>()?,
        ))
    })
}
/// Apply checked native custom cuts together on detached state.
fn apply(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let retained: Array1<bool> = read(args.required("retained")?)?;
    let cuts = args
        .list("cuts")?
        .iter()
        .map(cloned::<DynamicRegionCut>)
        .collect::<BridgeResult<Vec<_>>>()?;
    args.object("region")?.with::<Region, _>(|region| {
        let _activation = scoped(region, context);
        Ok(region_value(Region::Dynamic(
            dynamic(region)?
                .apply_trimmings(
                    samples.view(),
                    retained.view(),
                    &cuts,
                    default(args, "trial", false)?,
                    &geometry_options(args.optional("geometry_work"))?,
                )
                .map_err(region_error)?,
        )))
    })
}
/// Return explicit provider whole-set containment evidence and optional actual work.
fn subset(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let container = region(args.required("container")?)?;
    let _container_call = scoped(&container, context);
    args.object("region")?.with::<Region, _>(|region| {
        let _activation = scoped(region, context);
        to_value(
            &dynamic(region)?
                .geometry_subset_evidence(
                    &container,
                    &geometry_options(args.optional("geometry_work"))?,
                )
                .map_err(region_error)?,
        )
    })
}
/// Initialize a separate frozen custom region through the provider's actual rule.
fn initialize(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let initial = design_box(args.required("initial")?)?;
    args.object("region")?.with::<Region, _>(|region| {
        let _activation = scoped(region, context);
        Ok(region_value(Region::Dynamic(
            dynamic(region)?
                .initialize_from_box(&initial, &geometry_options(args.optional("geometry_work"))?)
                .map_err(region_error)?,
        )))
    })
}
/// Attach copied classified evidence without changing frozen custom geometry.
fn with_evidence(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    args.object("region")?.with::<Region, _>(|region| {
        let _activation = scoped(region, context);
        Ok(region_value(Region::Dynamic(
            dynamic(region)?
                .with_evidence(samples.view())
                .map_err(region_error)?,
        )))
    })
}
macro_rules! cut_getter {
    ($function:ident,$method:ident) => {
        /// Return copied native cut provenance without executable provider state.
        fn $function(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
            object.with::<DynamicRegionCut, _>(|value| to_value(&value.$method()))
        }
    };
}
cut_getter!(cut_metadata, metadata);
cut_getter!(cut_source, source_snapshot);
cut_getter!(cut_descriptor, descriptor);

/// Register real provider, analytical, restoration, and dynamic-cut native workflows.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    for operation in const {
        [
            Operation {
                name: "dynamic_region",
                family: "sso_regions",
                doc: "Freeze a callback-record provider. clone_region_snapshot returns an independent provider record. config_snapshot returns checked snapshot data. Native code owns freezing and validation. stateless=true promises that no provider callback keeps mutable state; working copies then share the callbacks without a snapshot call. A wrong promise lets one query change another.",
                params: &[
                    p("provider", Record),
                    k("snapshot", Optional(&Callback), "None"),
                    k("stateless", Bool, "false"),
                ],
                run: dynamic_region,
            },
            Operation {
                name: "analytical_region",
                family: "sso_regions",
                doc: "Freeze native nonpositive-score membership. A supplied score requires an explicit detached snapshot callback. Without box intersection, membership can extend outside domain metadata.",
                params: &[
                    p("domain", Object),
                    k("score", Optional(&Callback), "None"),
                    k("sampling_bounds", Optional(&Object), "None"),
                    k("consider_sampling_box", Bool, "true"),
                    k("descriptor", Optional(&Record), "None"),
                    k("snapshot", Optional(&Callback), "None"),
                ],
                run: analytical_region,
            },
            Operation {
                name: "region_metadata",
                family: "sso_regions",
                doc: "Export native data-only dynamic metadata without provider code.",
                params: &[p("region", Object)],
                run: region_metadata,
            },
            Operation {
                name: "RegionMetadata.from_json",
                family: "sso_regions",
                doc: "Decode and validate finite data-only metadata. This runs no restoration callback.",
                params: &[p("metadata", Text)],
                run: metadata_from_json,
            },
            Operation {
                name: "dynamic_trimming_candidates",
                family: "sso_regions",
                doc: "Return native dynamic proposal masks and opaque checked cuts.",
                params: &[
                    p("region", Object),
                    p("samples", RealArray),
                    p("target", UInt),
                    p("keep", BoolArray),
                    k("geometry_work", Optional(&Record), "None"),
                ],
                run: trimming,
            },
            Operation {
                name: "apply_dynamic_trimmings",
                family: "sso_regions",
                doc: "Apply native dynamic cuts together on detached state.",
                params: &[
                    p("region", Object),
                    p("samples", RealArray),
                    p("retained", BoolArray),
                    p("cuts", List),
                    k("trial", Bool, "false"),
                    k("geometry_work", Optional(&Record), "None"),
                ],
                run: apply,
            },
            Operation {
                name: "dynamic_subset_evidence",
                family: "sso_regions",
                doc: "Return provider whole-set containment proof and actual optional work.",
                params: &[
                    p("region", Object),
                    p("container", Object),
                    k("geometry_work", Optional(&Record), "None"),
                ],
                run: subset,
            },
            Operation {
                name: "initialize_dynamic_region",
                family: "sso_regions",
                doc: "Initialize a separate frozen custom region using its actual provider rule.",
                params: &[
                    p("region", Object),
                    p("initial", Object),
                    k("geometry_work", Optional(&Record), "None"),
                ],
                run: initialize,
            },
            Operation {
                name: "dynamic_region_with_evidence",
                family: "sso_regions",
                doc: "Attach freshly classified copied evidence without changing frozen geometry.",
                params: &[p("region", Object), p("samples", RealArray)],
                run: with_evidence,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique dynamic operation");
    }
    registry.register_class(const { Class{name:"RegionMetadata",doc:"Checked immutable native metadata. Factory: region_metadata or RegionMetadata.from_json. Contains no executable provider.",constructor: Option::None,methods:&[Method{name:"to_json",doc:"Encode finite data-only metadata without callbacks.",params:&[],run:metadata_json}],getters:&[Getter{name:"snapshot",doc:"Copied native snapshot fields with checked boxes.",get:metadata_snapshot},Getter{name:"data",doc:"Complete native export provenance.",get:metadata_data}]} }).expect("unique metadata class");
    registry.register_class(const { Class{name:"RegionRegistry",doc:"Explicit native restoration registry. Names never execute code automatically.",constructor:Some(Operation{name:"RegionRegistry",family:"sso_regions",doc:"Construct an empty explicit restore registry.",params:&[],run:registry_new}),methods:&[
        Method{name:"register",doc:"Register a restore callback receiving copied snapshot data and returning a detached provider record.",params:&[p("key",Text),p("version",UInt),p("restore",Callback),k("snapshot",Optional(&Callback),"None")],run:registry_register},
        Method{name:"restore",doc:"Restore through a matching explicit key/version and validate exact snapshot agreement.",params:&[p("metadata",Object)],run:registry_restore},
    ],getters:&[]} }).expect("unique restore registry class");
    registry.register_class(const { Class{name:"DynamicRegionCut",doc:"Opaque native custom cut with frozen source provenance. Obtained from dynamic_trimming_candidates. No public constructor.",constructor: Option::None,methods:&[],getters:&[Getter{name:"metadata",doc:"Copied data-only cut metadata.",get:cut_metadata},Getter{name:"source_snapshot",doc:"Native frozen source identity.",get:cut_source},Getter{name:"descriptor",doc:"Native implementation descriptor.",get:cut_descriptor}]} }).expect("unique dynamic cut class");
}
