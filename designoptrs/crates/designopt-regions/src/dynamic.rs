//! Custom region geometry with frozen snapshots and detached mutable callbacks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use designopt_core::DesignBox;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::base::{
    check_work, classify_box, unavailable, validate_contained, validate_domain, validate_points,
    validate_rate,
};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, MeasureEstimate, MeasureOptions, Region,
    RegionClassification, RegionCut, RegionDefinition, RegionError, RegionResult,
    RegionSamplingOptions, RegionSamplingRecord, RegionSamplingResult, RegionSamplingTermination,
    TrimmingProposal,
};

static NEXT_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(1);

/// Process-local identity of frozen geometry. This identity is not a portable equality proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RegionSnapshotId(u64);

/// Data needed before an explicit registry may attempt restoration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum RegionRestorePolicy {
    /// Exported metadata is insufficient to restore executable geometry.
    #[default]
    MetadataOnly,
    /// A matching registry entry must interpret the exported configuration.
    RequiresRegistry {
        /// Explicit registry name. It is not a module path to execute automatically.
        key: String,
        /// Positive version of the registry's configuration schema.
        version: u32,
    },
}

/// Declared custom implementation and configuration. Equal descriptors need not mean equal sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionDescriptor {
    /// Stable name declared by the provider author.
    pub implementation: String,
    /// Positive version of the implementation configuration schema.
    pub schema_version: u32,
    /// Data only. Callbacks and opaque native objects are not encoded here.
    pub configuration: Value,
    /// Restoration dependency. Registration alone does not guarantee restoration.
    pub restore: RegionRestorePolicy,
}

impl RegionDescriptor {
    /// Validate an implementation name, positive schema version, and data-only configuration.
    /// Return a descriptor whose default restoration policy is metadata only.
    pub fn new(
        implementation: impl Into<String>,
        schema_version: u32,
        configuration: Value,
    ) -> RegionResult<Self> {
        let descriptor = Self {
            implementation: implementation.into(),
            schema_version,
            configuration,
            restore: RegionRestorePolicy::MetadataOnly,
        };
        descriptor.validate()?;
        Ok(descriptor)
    }

    /// Set a validated explicit restore policy. Return the updated descriptor.
    pub fn with_restore_policy(mut self, restore: RegionRestorePolicy) -> RegionResult<Self> {
        self.restore = restore;
        self.validate()?;
        Ok(self)
    }

    /// Reject empty identities and invalid restore schema versions. Return no transformed data.
    fn validate(&self) -> RegionResult<()> {
        if self.implementation.trim().is_empty() || self.schema_version == 0 {
            return Err(invalid(
                "custom regions need a nonempty implementation and positive schema version",
            ));
        }
        if let RegionRestorePolicy::RequiresRegistry { key, version } = &self.restore
            && (key.trim().is_empty() || *version == 0)
        {
            return Err(invalid(
                "restore registry keys must be nonempty and versions must be positive",
            ));
        }
        Ok(())
    }
}

/// Independent custom capabilities. Every optional operation is absent by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RegionCapabilities {
    /// A custom direct sampling provider exists.
    pub sampling: bool,
    /// Generic uniform proposal-box rejection is explicitly permitted.
    pub rejection_sampling: bool,
    /// An exact ambient measure provider exists.
    pub exact_measure: bool,
    /// A measure provider with complete numerical evidence exists.
    pub measure: bool,
    /// Initialization through the custom mathematical rule exists.
    pub initialize: bool,
    /// Geometry growth through the custom mathematical rule exists.
    pub growth: bool,
    /// Custom proposal and application providers both exist.
    pub trimming: bool,
    /// A geometric change provider exists.
    pub geometry_change: bool,
    /// A whole-set containment proof provider exists.
    pub containment: bool,
    /// Proposal masks are exact and independent of previously applied cuts. Requires `trimming`.
    /// Keep it false when fitting can change more labels than the mask predicts; component
    /// optimization then ranks each proposal by its actual trial geometry.
    pub exact_proposal_masks: bool,
}

/// Copied geometry metadata. Private fields prevent later mutation through retained references.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DynamicRegionSnapshot {
    descriptor: RegionDescriptor,
    bounds: DesignBox,
    sampling_box: DesignBox,
    membership_box: Option<DesignBox>,
    definition: Option<RegionDefinition>,
    capabilities: RegionCapabilities,
    complete_dependency_key: Option<String>,
}

impl DynamicRegionSnapshot {
    /// Validate copied domain, proposal bounds, optional certified membership bounds, and evidence.
    /// The membership box may extend outside the declared domain. Evidence has one local point per row.
    pub fn new(
        descriptor: RegionDescriptor,
        bounds: DesignBox,
        sampling_box: DesignBox,
        membership_box: Option<DesignBox>,
        definition: Option<RegionDefinition>,
        capabilities: RegionCapabilities,
    ) -> RegionResult<Self> {
        let snapshot = Self {
            descriptor,
            bounds,
            sampling_box,
            membership_box,
            definition,
            capabilities,
            complete_dependency_key: None,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Declare a nonempty key covering all geometry and external dependencies. Return this snapshot.
    /// The caller owns this completeness claim. A display identity does not qualify.
    pub fn with_complete_dependency_key(mut self, key: impl Into<String>) -> RegionResult<Self> {
        let key = key.into();
        if key.trim().is_empty() {
            return Err(invalid("a complete dependency key must be nonempty"));
        }
        self.complete_dependency_key = Some(key);
        Ok(self)
    }

    /// Return declared implementation and configuration metadata without copying it.
    pub fn descriptor(&self) -> &RegionDescriptor {
        &self.descriptor
    }
    /// Return the finite positive-width declared domain in local coordinate order.
    pub fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    /// Return the contained proposal box. This is not automatically a membership certificate.
    pub fn sampling_box(&self) -> &DesignBox {
        &self.sampling_box
    }
    /// Return certified outer membership bounds, or None when no finite certificate is supplied.
    pub fn membership_box(&self) -> Option<&DesignBox> {
        self.membership_box.as_ref()
    }
    /// Return copied finite evidence, or None when no evidence was attached.
    pub fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    /// Return the explicit independent capability declarations.
    pub fn capabilities(&self) -> &RegionCapabilities {
        &self.capabilities
    }
    /// Return an explicitly complete dependency key, or None to disable geometry-dependent reuse.
    pub fn cache_dependency_key(&self) -> Option<&str> {
        self.complete_dependency_key.as_deref()
    }

    /// Check domain, dimensions, evidence, capabilities, and cache declarations without model work.
    fn validate(&self) -> RegionResult<()> {
        self.descriptor.validate()?;
        validate_domain(&self.bounds)?;
        validate_contained(&self.bounds, &self.sampling_box)?;
        if self
            .membership_box
            .as_ref()
            .is_some_and(|bounds| bounds.dimension() != self.bounds.dimension())
        {
            return Err(invalid(
                "membership certificate and region dimensions differ",
            ));
        }
        if let Some(definition) = &self.definition {
            validate_points(definition.samples().view(), self.bounds.dimension())?;
        }
        if self.capabilities.exact_proposal_masks && !self.capabilities.trimming {
            return Err(invalid(
                "exact proposal masks require the trimming capability",
            ));
        }
        if self
            .complete_dependency_key
            .as_ref()
            .is_some_and(|key| key.trim().is_empty())
        {
            return Err(invalid("a complete dependency key must be nonempty"));
        }
        Ok(())
    }
}

/// Optional actual provider work. None means unreported or inapplicable, never zero work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DynamicWorkEvidence {
    /// Geometry cells actually examined, if applicable and reported.
    pub geometry_cells: Option<usize>,
    /// Trimming or comparison candidates actually examined, if reported.
    pub candidates: Option<usize>,
    /// Membership rows actually evaluated, if reported.
    pub membership_evaluations: Option<usize>,
    /// Callback invocations actually executed, if reported.
    pub callback_calls: Option<usize>,
    /// Measured duration in seconds, if reported.
    pub elapsed_seconds: Option<f64>,
}

/// Provider-defined normalized geometric change and its actual completion evidence.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DynamicGeometryEvidence {
    /// Finite nonnegative change only when the calculation completed.
    pub change: Option<f64>,
    /// True only when the geometric comparison completed.
    pub complete: bool,
    /// Exact reason for an incomplete comparison. None for complete results.
    pub status: Option<GeometryStatus>,
    /// Provider-defined metric name. This does not imply a native Hausdorff calculation.
    pub metric: String,
    /// Actual provider work, if reported.
    pub work: Option<DynamicWorkEvidence>,
    /// Provider numerical tolerance, if applicable and known.
    pub numerical_tolerance: Option<f64>,
}

/// Provider-defined whole-set containment evidence. Sample agreement alone is insufficient.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DynamicSubsetEvidence {
    /// A proved Boolean result, or None when containment could not be decided.
    pub is_subset: Option<bool>,
    /// True only when the whole-set containment decision completed.
    pub complete: bool,
    /// Exact reason for an incomplete decision. None for complete results.
    pub status: Option<GeometryStatus>,
    /// Name of the proof method supplied by the provider.
    pub method: String,
    /// Actual provider work, if reported.
    pub work: Option<DynamicWorkEvidence>,
}

/// Detached custom trimming state. Implementations must not share mutable semantic state on cloning.
///
/// The `Send + Sync` bounds let a `RegionCut` cross threads and be shared by threads, for example in
/// a result that a worker thread returns. The wrapper only reads a retained payload through `&self`.
pub trait DynamicCutPayload: Send + Sync {
    /// Return an independently mutable copy, or a typed failure. Never return a shallow mutable alias.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>>;
    /// Return the payload for checked native type recovery. No ownership or mutable reference escapes.
    fn as_any(&self) -> &dyn Any;
}

/// One provider proposal before the wrapper attaches its frozen origin identity.
pub struct DynamicTrimmingProposal {
    /// One removal label per input row. True means the proposal removes that row.
    pub removal: Array1<bool>,
    /// Data-only description for export and diagnostics.
    pub metadata: Value,
    /// Opaque update data. The wrapper detaches it before retaining or applying it.
    pub payload: Box<dyn DynamicCutPayload>,
}

/// Frozen custom cut. Executable payloads are omitted from serialization.
#[derive(Clone)]
pub struct DynamicRegionCut {
    source_snapshot: RegionSnapshotId,
    descriptor: RegionDescriptor,
    metadata: Value,
    payload: Arc<dyn DynamicCutPayload>,
}

impl DynamicRegionCut {
    /// Return the process-local frozen geometry that produced this description.
    pub fn source_snapshot(&self) -> RegionSnapshotId {
        self.source_snapshot
    }
    /// Return the declared implementation that produced this description.
    pub fn descriptor(&self) -> &RegionDescriptor {
        &self.descriptor
    }
    /// Return data-only diagnostic information without exposing executable state.
    pub fn metadata(&self) -> &Value {
        &self.metadata
    }
    /// Return a detached payload for one application, or a typed clone failure.
    pub fn detached_payload(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        self.payload.clone_box()
    }
}

impl fmt::Debug for DynamicRegionCut {
    /// Format copied cut metadata. Executable callback and payload internals remain private.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DynamicRegionCut")
            .field("source_snapshot", &self.source_snapshot)
            .field("descriptor", &self.descriptor)
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}

impl Serialize for DynamicRegionCut {
    /// Export cut metadata without its payload. No executable restoration is implied.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Metadata<'a> {
            source_snapshot: RegionSnapshotId,
            descriptor: &'a RegionDescriptor,
            metadata: &'a Value,
        }
        Metadata {
            source_snapshot: self.source_snapshot,
            descriptor: &self.descriptor,
            metadata: &self.metadata,
        }
        .serialize(serializer)
    }
}

/// Mutable native callbacks for one detached working region.
///
/// The `Send + Sync` bounds let a `Region` cross threads: a worker thread can receive or return a
/// frozen region, and threads can share the retained provider through `&self`. The wrapper calls
/// only `clone_box`, `config_snapshot`, and `score_is_unavailable` on the retained provider; every
/// mutable operation runs on a detached working copy, on the thread that asks for it.
/// A provider whose callbacks must run on one thread (for example, host-language callbacks) keeps
/// its host state on that thread and returns a `RegionError::CallbackFailure` when another thread
/// calls it. It must not block or run the callback on the wrong thread.
///
/// clone_box and config_snapshot must leave the retained provider unchanged. A clone must detach
/// all mutable geometry, callback captures, model parameters, and proposal state that affects results.
/// Mutable caches are allowed. Query results must not depend on an unrecorded external model revision.
/// Providers must honor every applicable work cap before work and report only actual completed work.
pub trait DynamicRegionProvider: Any + Send + Sync {
    /// Return an independently mutable provider copy, or a typed failure.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>>;
    /// Return copied, validated configuration metadata without executing numerical operations.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot>;
    /// Classify finite sample rows of local dimension. Return aligned authoritative labels and non-NaN scores.
    /// A provider that declares `score_is_unavailable` returns NaN scores instead.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification>;
    /// Return true when this provider has no score at all, so its scores are NaN. The default is false.
    /// Membership is unaffected. A score-dependent operation then raises an error.
    fn score_is_unavailable(&self) -> bool {
        false
    }
    /// Sample at most count finite inside rows using the supplied generator and explicit work limits.
    /// Returned counts include provider work. The wrapper adds its independent validation membership work.
    fn sample(
        &mut self,
        _count: usize,
        _rng: &mut dyn RngCore,
        _options: &RegionSamplingOptions,
    ) -> RegionResult<RegionSamplingResult> {
        Err(missing("sampling"))
    }
    /// Return a nonnegative exact ambient measure, or None when an exact calculation is unavailable.
    fn exact_measure(&mut self, _policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(None)
    }
    /// Return an exact or estimated measure with actual work and the requested seed and sample policy.
    fn measure(
        &mut self,
        _options: &MeasureOptions,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<MeasureEstimate> {
        Err(missing("measure"))
    }
    /// Construct separate custom geometry from a contained local box. Preserve the declared domain.
    fn initialize_from_box(
        &mut self,
        _initial: &DesignBox,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Err(missing("initialization"))
    }
    /// Grow the custom set by a finite nonnegative domain-relative rate. Preserve the declared domain.
    fn expanded(
        &mut self,
        _rate: f64,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Err(missing("growth"))
    }
    /// Propose aligned removal masks and opaque update data for one valid rejected row.
    fn propose_trimming(
        &mut self,
        _samples: ArrayView2<'_, f64>,
        _target: usize,
        _keep: ArrayView1<'_, bool>,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        Err(missing("trimming proposals"))
    }
    /// Apply all selected detached descriptions together. trial=true ranks a separate trial geometry.
    /// Return a separate provider. Retained labels describe samples; they do not define unsampled membership.
    fn apply_trimmings(
        &mut self,
        _samples: ArrayView2<'_, f64>,
        _retained: ArrayView1<'_, bool>,
        _payloads: &[Box<dyn DynamicCutPayload>],
        _trial: bool,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Err(missing("trimming application"))
    }
    /// Compare matching declared domains using a named normalized metric and actual proof evidence.
    fn geometry_change(
        &mut self,
        _current: &Region,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        Err(missing("geometry comparison"))
    }
    /// Decide whole-set containment using a named proof method. Finite sample agreement is insufficient.
    fn geometry_subset_evidence(
        &mut self,
        _container: &Region,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        Err(missing("containment proof"))
    }
}

/// Frozen custom geometry: a region whose membership rule comes from a [`DynamicRegionProvider`].
///
/// `DynamicRegion::new` clones the provider, checks that the clone declares the same snapshot, and
/// retains it behind `Arc` (atomic reference counting). A region clone therefore costs two counter
/// increments, runs no callback, cannot fail, and can cross threads. Each numerical operation runs on
/// another detached clone; operations that change geometry return a new frozen region with a new
/// [`RegionSnapshotId`]. Every optional operation needs an explicit [`RegionCapabilities`] declaration
/// and provider; a missing one returns [`GeometryStatus::CapabilityUnavailable`](crate::GeometryStatus::CapabilityUnavailable).
/// [`analytical_region`] builds a query-only region from a score callback.
///
/// The wrapper cannot inspect callback mathematics, so it protects the earlier geometry structurally.
/// Retained providers are only read; mutation happens on working copies. This makes a frozen region
/// a fixed rule, provided that the provider author detaches every mutable value that affects results
/// (parameters, captures, geometry, payloads). Generic `Clone` does not prove this.
///
/// Finite queries can refute a membership-box certificate ([`CandidateRegion::membership_box`](crate::CandidateRegion::membership_box))
/// but never establish it, so the provider owns that whole-set claim, and also every containment proof.
/// Without a certificate, rejection sampling and generic measure estimation see only the intersection
/// with the proposal box. The wrapper re-classifies each sampled row and charges that work to the proposal cap.
/// Absent work counters mean unreported, not zero. No failure becomes a zero measure, a no-op growth,
/// an empty region, or a successful proof.
///
/// Export is data only: it holds no provider, closure, or cut payload. [`RegionRegistry`] restores a
/// region only through an explicitly registered callback, and matching metadata cannot prove that the
/// restored rule equals the original. Geometry-dependent cache reuse needs a complete dependency key
/// (`with_complete_dependency_key`); a snapshot identity is process-local and is not such a key.
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_regions::{AnalyticalScoreProvider, RegionDescriptor, RegionResult, analytical_region};
/// use ndarray::{Array1, ArrayView2, array};
///
/// #[derive(Clone)]
/// struct DiskScore { radius: f64 }
///
/// impl AnalyticalScoreProvider for DiskScore {
///     fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
///         Ok(Box::new(self.clone()))
///     }
///     fn score(&mut self, points: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
///         Ok(Array1::from_shape_fn(points.nrows(), |row| {
///             points[[row, 0]].hypot(points[[row, 1]]) - self.radius
///         }))
///     }
/// }
///
/// # fn main() -> RegionResult<()> {
/// // The declared domain is small, but the score alone decides membership here.
/// let region = analytical_region(
///     RegionDescriptor::new("example.disk", 1, serde_json::json!({"radius": 2.0}))?,
///     DesignBox::new(array![-0.5, -0.5], array![0.5, 0.5])?,
///     None,
///     false,
///     Some(Box::new(DiskScore { radius: 2.0 })),
/// )?;
/// let result = region.classify(array![[1.5, 0.0], [1.5, 1.5]].view())?;
/// assert_eq!(result.is_inside, array![true, false]);
/// assert!(region.membership_box().is_none());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct DynamicRegion {
    snapshot: Arc<DynamicRegionSnapshot>,
    provider: Arc<dyn DynamicRegionProvider>,
    id: RegionSnapshotId,
}

impl fmt::Debug for DynamicRegion {
    /// Format copied region metadata without exposing callbacks or opaque model state.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DynamicRegion")
            .field("snapshot", &self.snapshot)
            .field("snapshot_id", &self.id)
            .finish_non_exhaustive()
    }
}

impl Serialize for DynamicRegion {
    /// Serialize data-only metadata. An explicit registry is required for any executable restore attempt.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.export_metadata().serialize(serializer)
    }
}

impl DynamicRegion {
    /// Detach a provider and copy its configuration into an immutable region.
    ///
    /// # Errors
    ///
    /// The provider's snapshot or clone failure, an invalid snapshot, `CallbackFailure` when the
    /// detached clone declares another snapshot, and `InvalidInput` when the process-local snapshot
    /// identities are exhausted.
    pub fn new(provider: Box<dyn DynamicRegionProvider>) -> RegionResult<Self> {
        let expected = provider.config_snapshot()?;
        expected.validate()?;
        let detached = provider.clone_box()?;
        let snapshot = detached.config_snapshot()?;
        snapshot.validate()?;
        if snapshot != expected {
            return Err(RegionError::CallbackFailure {
                operation: "clone_box".into(),
                message: "detached clone changed its declared configuration snapshot".into(),
            });
        }
        let id = NEXT_SNAPSHOT_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map(RegionSnapshotId)
            .map_err(|_| invalid("process-local region snapshot identities are exhausted"))?;
        Ok(Self {
            snapshot: Arc::new(snapshot),
            provider: Arc::from(detached),
            id,
        })
    }

    /// Return the copied configuration and diagnostic metadata without executing callbacks.
    pub fn snapshot(&self) -> &DynamicRegionSnapshot {
        &self.snapshot
    }
    /// Return the retained provider for type inspection, for example to recover a typed callback error.
    ///
    /// Do not mutate retained logical geometry through it. Mutable operations still execute only on
    /// detached copies.
    pub fn provider_as_any(&self) -> &dyn Any {
        self.provider.as_ref()
    }
    /// Return the declared implementation and data-only configuration.
    pub fn descriptor(&self) -> &RegionDescriptor {
        self.snapshot.descriptor()
    }
    /// Return the declared independent capabilities.
    pub fn capabilities(&self) -> &RegionCapabilities {
        self.snapshot.capabilities()
    }
    /// Return this process-local frozen geometry identity. It is not a complete cache dependency key.
    pub fn snapshot_id(&self) -> RegionSnapshotId {
        self.id
    }
    /// Return the finite positive-width declared domain.
    pub fn bounds(&self) -> &DesignBox {
        self.snapshot.bounds()
    }
    /// Return finite proposal bounds contained in the declared domain.
    pub fn sampling_box(&self) -> &DesignBox {
        self.snapshot.sampling_box()
    }
    /// Return a certified outer membership box, or None when no certificate is declared.
    pub fn membership_box(&self) -> Option<&DesignBox> {
        self.snapshot.membership_box()
    }
    /// Return copied retained evidence, or None before evidence is attached.
    pub fn definition(&self) -> Option<&RegionDefinition> {
        self.snapshot.definition()
    }
    /// Return an explicitly complete geometry/dependency key, or None to disable dependent cache reuse.
    pub fn cache_dependency_key(&self) -> Option<&str> {
        self.snapshot.cache_dependency_key()
    }

    /// Return whether the provider of this region has no score, so that its scores are NaN.
    pub fn score_is_unavailable(&self) -> bool {
        self.provider.score_is_unavailable()
    }

    /// Validate local finite samples and classify them on detached mutable state.
    /// Return one authoritative label and non-NaN ranking score per row. Signed infinities are retained.
    /// A provider without a score returns NaN scores, which mean unavailable.
    pub fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        validate_points(samples, self.bounds().dimension())?;
        let mut provider = self.working_copy()?;
        let result = provider.classify(samples)?;
        validate_classification(&result, samples.nrows(), provider.score_is_unavailable())?;
        if let Some(bounds) = self.membership_box() {
            let bounded = bounds.contains(samples)?;
            if result
                .is_inside
                .iter()
                .zip(bounded.iter())
                .any(|(&inside, &contained)| inside && !contained)
            {
                return Err(invalid(
                    "provider membership contradicts its certified membership box",
                ));
            }
        }
        Ok(result)
    }

    /// Query the explicit exact provider on detached state. Missing exact capability returns None.
    pub fn exact_measure(&self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        if !self.capabilities().exact_measure {
            return Ok(None);
        }
        let value = self.working_copy()?.exact_measure(policy)?;
        if let Some(value) = value {
            validate_measure_scalar(value)?;
        }
        Ok(value)
    }

    /// Query the explicit measure provider with positive sample count and bounded actual work.
    /// Require finite confidence strictly between zero and one, and a positive `evaluation_batch_size` when one is
    /// given, before any provider callback. The provider receives the options unchanged and decides its own batching;
    /// the returned record echoes the requested `evaluation_batch_size`, whatever the provider wrote there.
    /// A proposal-box fallback is not reported as an exact ambient measure.
    pub fn measure(
        &self,
        options: &MeasureOptions,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<MeasureEstimate> {
        self.require(self.capabilities().measure, "measure")?;
        if options.number_samples == Some(0) {
            return Err(invalid("measure number_samples must be positive"));
        }
        if options.evaluation_batch_size == Some(0) {
            return Err(invalid("evaluation_batch_size must be positive"));
        }
        if !options.confidence_level.is_finite()
            || options.confidence_level <= 0.0
            || options.confidence_level >= 1.0
        {
            return Err(invalid(
                "confidence_level must lie strictly between zero and one",
            ));
        }
        let mut resolved = options.clone();
        resolved.number_samples = Some(
            options
                .number_samples
                .unwrap_or_else(|| self.default_measure_samples()),
        );
        let mut result = self.working_copy()?.measure(&resolved, policy)?;
        validate_measure_estimate(&result, &resolved, self.capabilities())?;
        result.evaluation_batch_size = options.evaluation_batch_size;
        Ok(result)
    }

    /// Sample through the explicit custom provider. Generic rejection sampling is a separate declared capability.
    /// Validate every returned row against frozen membership and charge that additional work to the proposal cap.
    pub fn sample(
        &self,
        count: usize,
        rng: &mut dyn RngCore,
        options: &RegionSamplingOptions,
    ) -> RegionResult<RegionSamplingResult> {
        self.require(self.capabilities().sampling, "sampling")?;
        if options.maximum_refill_batch_size == Some(0) {
            return Err(invalid(
                "sampling maximum_refill_batch_size must be positive",
            ));
        }
        count
            .checked_mul(self.bounds().dimension())
            .ok_or_else(|| invalid("sample matrix exceeds addressable memory"))?;
        let start = Instant::now();
        let mut result = self.working_copy()?.sample(count, rng, options)?;
        validate_sampling_result(&result, count, self.bounds().dimension(), options)?;
        let verification = result
            .samples
            .nrows()
            .checked_add(result.padding_samples.nrows())
            .ok_or_else(|| invalid("sampling validation counter overflowed"))?;
        let total = result
            .attempted_count
            .checked_add(verification)
            .ok_or_else(|| invalid("sampling work counter overflowed"))?;
        check_work(
            total,
            options.maximum_evaluations,
            "custom sampling including validation membership",
        )?;
        if result.samples.nrows() > 0
            && self
                .classify(result.samples.view())?
                .is_inside
                .iter()
                .any(|inside| !inside)
        {
            return Err(invalid(
                "custom sampler returned an outside point as accepted",
            ));
        }
        if result.padding_samples.nrows() > 0
            && self
                .classify(result.padding_samples.view())?
                .is_inside
                .iter()
                .any(|inside| *inside)
        {
            return Err(invalid(
                "custom sampler returned an inside point as rejected padding",
            ));
        }
        result.attempted_count = total;
        if let Some(history) = &mut result.history
            && verification > 0
        {
            history.push(RegionSamplingRecord {
                accepted: result.samples.nrows(),
                proposals: total,
                batches: result.batches,
            });
        }
        result.elapsed_seconds = start.elapsed().as_secs_f64();
        Ok(result)
    }

    /// Initialize the actual custom geometry from a contained local box. Return a new frozen region.
    pub fn initialize_from_box(
        &self,
        initial: &DesignBox,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        self.require(self.capabilities().initialize, "initialization")?;
        validate_contained(self.bounds(), initial)?;
        self.freeze_result(self.working_copy()?.initialize_from_box(initial, policy)?)
    }

    /// Grow the actual custom geometry by a finite nonnegative domain-relative rate. Keep the declared domain.
    pub fn expanded(&self, rate: f64, policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        self.require(self.capabilities().growth, "growth")?;
        validate_rate(rate)?;
        self.freeze_result(self.working_copy()?.expanded(rate, policy)?)
    }

    /// Attach copied geometry-labeled finite evidence without refitting or changing the custom set.
    pub fn with_evidence(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        let labels = self.classify(samples)?.is_inside;
        let mut snapshot = self.snapshot.as_ref().clone();
        snapshot.definition = Some(RegionDefinition::new(samples.to_owned(), labels)?);
        Ok(Self {
            snapshot: Arc::new(snapshot),
            provider: Arc::clone(&self.provider),
            id: self.id,
        })
    }

    /// Propose custom removal masks for a valid target and aligned protected-row labels.
    /// Retain independently copied opaque descriptions and their exact frozen origin identity.
    pub fn propose_trimming(
        &self,
        samples: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<TrimmingProposal>> {
        self.require(self.capabilities().trimming, "trimming proposals")?;
        validate_points(samples, self.bounds().dimension())?;
        if keep.len() != samples.nrows() || target >= samples.nrows() {
            return Err(invalid(
                "trimming needs aligned keep labels and a valid target row",
            ));
        }
        let proposed = self
            .working_copy()?
            .propose_trimming(samples, target, keep, policy)?;
        proposed
            .into_iter()
            .map(|proposal| {
                if proposal.removal.len() != samples.nrows() {
                    return Err(invalid(
                        "custom proposal removal masks must match sample rows",
                    ));
                }
                let cut = DynamicRegionCut {
                    source_snapshot: self.id,
                    descriptor: self.descriptor().clone(),
                    metadata: proposal.metadata,
                    payload: Arc::from(proposal.payload.clone_box()?),
                };
                Ok(TrimmingProposal {
                    removal: proposal.removal,
                    cut: RegionCut::Dynamic(cut),
                })
            })
            .collect()
    }

    /// Apply one matching custom cut to aligned rows and labels. Return separate trial or final geometry.
    pub fn apply_trimming(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cut: &DynamicRegionCut,
        trial: bool,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        self.apply_trimmings(samples, retained, std::slice::from_ref(cut), trial, policy)
    }

    /// Apply every selected custom cut together on detached provider and payload copies.
    /// Reject stale or foreign cuts. An empty update only attaches freshly classified evidence.
    pub fn apply_trimmings(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cuts: &[DynamicRegionCut],
        trial: bool,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        self.require(self.capabilities().trimming, "trimming application")?;
        validate_points(samples, self.bounds().dimension())?;
        if retained.len() != samples.nrows() {
            return Err(invalid("trimming retained labels must match sample rows"));
        }
        if cuts
            .iter()
            .any(|cut| cut.source_snapshot != self.id || cut.descriptor != *self.descriptor())
        {
            return Err(invalid(
                "custom cut belongs to a different provider or frozen geometry",
            ));
        }
        if cuts.is_empty() {
            return self.with_evidence(samples);
        }
        let payloads = cuts
            .iter()
            .map(DynamicRegionCut::detached_payload)
            .collect::<RegionResult<Vec<_>>>()?;
        self.freeze_result(
            self.working_copy()?
                .apply_trimmings(samples, retained, &payloads, trial, policy)?,
        )
    }

    /// Compare matching declared domains using provider-defined proof evidence and applicable work limits.
    pub fn geometry_change(
        &self,
        current: &Region,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        self.require(self.capabilities().geometry_change, "geometry comparison")?;
        if self.bounds() != current.bounds() {
            return Err(invalid("geometry comparison domains must match"));
        }
        let result = self.working_copy()?.geometry_change(current, policy)?;
        validate_completion(result.complete, result.change.is_some(), result.status)?;
        if result.metric.trim().is_empty() {
            return Err(invalid("custom geometry comparison needs a metric name"));
        }
        if result
            .change
            .is_some_and(|change| !change.is_finite() || change < 0.0)
            || result
                .numerical_tolerance
                .is_some_and(|tolerance| !tolerance.is_finite() || tolerance < 0.0)
        {
            return Err(invalid(
                "custom geometry change and tolerance must be finite and nonnegative",
            ));
        }
        validate_work(result.work.as_ref(), policy)?;
        Ok(result)
    }

    /// Return a whole-set containment decision and its actual provider evidence.
    pub fn geometry_subset_evidence(
        &self,
        container: &Region,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        self.require(self.capabilities().containment, "containment proof")?;
        if self.bounds() != container.bounds() {
            return Err(invalid("custom containment domains must match"));
        }
        let result = self
            .working_copy()?
            .geometry_subset_evidence(container, policy)?;
        validate_completion(result.complete, result.is_subset.is_some(), result.status)?;
        if result.method.trim().is_empty() {
            return Err(invalid("custom containment needs a proof method name"));
        }
        validate_work(result.work.as_ref(), policy)?;
        Ok(result)
    }

    /// Return a proved containment Boolean. Incomplete evidence produces its exact unavailable status.
    pub fn geometry_is_subset(
        &self,
        container: &Region,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<bool> {
        let evidence = self.geometry_subset_evidence(container, policy)?;
        match evidence.is_subset {
            Some(value) => Ok(value),
            None => Err(unavailable(
                evidence
                    .status
                    .unwrap_or(GeometryStatus::CapabilityUnavailable),
                "custom containment proof did not complete",
            )),
        }
    }

    /// Reject missing component optimization capabilities before evaluator work.
    /// Total measure needs a provider or a finite certified membership box for generic estimation.
    pub fn require_component_capabilities(&self) -> RegionResult<()> {
        let capabilities = self.capabilities();
        if !capabilities.initialize
            || !capabilities.growth
            || !capabilities.trimming
            || !capabilities.geometry_change
            || !capabilities.containment
            || (!capabilities.measure
                && !capabilities.exact_measure
                && self.membership_box().is_none())
        {
            return Err(invalid(
                "custom component regions require initialization, growth, trimming, comparison, containment, and total-measure support",
            ));
        }
        Ok(())
    }

    /// Copy data-only region metadata. An export holds no executable callbacks and promises no portable restore.
    pub fn export_metadata(&self) -> DynamicRegionExport {
        DynamicRegionExport {
            source_snapshot: self.id,
            snapshot: self.snapshot.as_ref().clone(),
        }
    }

    /// Detach mutable state for one operation.
    /// `new` checks that a clone keeps the configuration, so a query does not copy the snapshot again.
    /// The cost of a query therefore does not grow with the stored evidence of the snapshot.
    fn working_copy(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.provider.clone_box()
    }

    /// Freeze returned geometry and reject changes to declared domain or implementation identity.
    fn freeze_result(&self, provider: Box<dyn DynamicRegionProvider>) -> RegionResult<Self> {
        let result = Self::new(provider)?;
        if result.bounds() != self.bounds()
            || result.descriptor().implementation != self.descriptor().implementation
            || result.descriptor().schema_version != self.descriptor().schema_version
        {
            return Err(invalid(
                "custom geometry updates must preserve their declared domain and implementation identity",
            ));
        }
        Ok(result)
    }

    /// Return a typed unavailable error when the explicitly requested provider is absent.
    fn require(&self, present: bool, operation: &str) -> RegionResult<()> {
        if present {
            Ok(())
        } else {
            Err(missing(operation))
        }
    }
}

impl CandidateRegion for DynamicRegion {
    /// Return copied finite declared bounds.
    fn bounds(&self) -> &DesignBox {
        DynamicRegion::bounds(self)
    }
    /// Return copied contained proposal bounds.
    fn sampling_box(&self) -> &DesignBox {
        DynamicRegion::sampling_box(self)
    }
    /// Return the optional certified outer membership box.
    fn membership_box(&self) -> Option<&DesignBox> {
        DynamicRegion::membership_box(self)
    }
    /// Return retained finite evidence, if supplied.
    fn definition(&self) -> Option<&RegionDefinition> {
        DynamicRegion::definition(self)
    }
    /// Classify finite local sample rows on detached mutable callback state.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        DynamicRegion::classify(self, samples)
    }
    /// Query exact ambient measure when explicitly available. Return None otherwise.
    fn exact_measure(&self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        DynamicRegion::exact_measure(self, policy)
    }
    /// Grow actual custom geometry with a finite nonnegative domain-relative rate.
    fn expanded(&self, rate: f64, policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        DynamicRegion::expanded(self, rate, policy)
    }
    /// Mark this region as callback-dependent geometry.
    fn is_dynamic(&self) -> bool {
        true
    }
    /// Return a complete dependency key only when explicitly supplied by the provider.
    fn cache_dependency_key(&self) -> Option<&str> {
        DynamicRegion::cache_dependency_key(self)
    }
    /// Expose dynamic capability dispatch without requiring native type downcasts.
    fn as_dynamic(&self) -> Option<&DynamicRegion> {
        Some(self)
    }
}

/// Analytical score callback with an explicit detached snapshot operation.
///
/// The `Send + Sync` bounds follow from `DynamicRegionProvider`: the analytical region retains one
/// score provider inside its frozen provider.
pub trait AnalyticalScoreProvider: Send + Sync {
    /// Copy all mutable score parameters and model state. Sharing immutable code is allowed.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>>;
    /// Return one non-NaN score per finite local sample row. Nonpositive scores define membership.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>>;
}

/// Construct a query-only region whose membership is a nonpositive analytical score.
///
/// `sampling_bounds` is clipped to the positive-width domain `bounds` and becomes the proposal box;
/// `None` uses `bounds`. An omitted `score` accepts every point before the box intersection. With
/// `consider_sampling_box` true, membership is the intersection with the clipped proposal box, the
/// score is the maximum of the analytical and box scores, and the proposal box certifies membership.
/// With `consider_sampling_box` false, classification can accept points outside `bounds` and gives
/// no certified membership box. Without a score and without a box, scores are NaN (unavailable), and
/// score-dependent operations fail. The only declared operation is proposal-box rejection sampling;
/// growth, measure, and proofs are unavailable.
///
/// # Errors
///
/// `InvalidInput` for an invalid domain or descriptor, `sampling_bounds` of another dimension, or an
/// empty intersection of `sampling_bounds` with `bounds`.
pub fn analytical_region(
    descriptor: RegionDescriptor,
    bounds: DesignBox,
    sampling_bounds: Option<DesignBox>,
    consider_sampling_box: bool,
    score: Option<Box<dyn AnalyticalScoreProvider>>,
) -> RegionResult<DynamicRegion> {
    validate_domain(&bounds)?;
    let proposal = match sampling_bounds {
        None => bounds.clone(),
        Some(proposal) => {
            if proposal.dimension() != bounds.dimension() {
                return Err(invalid(
                    "analytical sampling bounds and region dimensions differ",
                ));
            }
            let lower = Array1::from_shape_fn(bounds.dimension(), |j| {
                bounds.lower()[j].max(proposal.lower()[j])
            });
            let upper = Array1::from_shape_fn(bounds.dimension(), |j| {
                bounds.upper()[j].min(proposal.upper()[j])
            });
            DesignBox::new(lower, upper)?
        }
    };
    let snapshot = DynamicRegionSnapshot::new(
        descriptor,
        bounds,
        proposal.clone(),
        consider_sampling_box.then_some(proposal),
        None,
        RegionCapabilities {
            rejection_sampling: true,
            ..RegionCapabilities::default()
        },
    )?;
    DynamicRegion::new(Box::new(AnalyticalProvider {
        snapshot,
        score,
        consider_sampling_box,
    }))
}

struct AnalyticalProvider {
    snapshot: DynamicRegionSnapshot,
    score: Option<Box<dyn AnalyticalScoreProvider>>,
    consider_sampling_box: bool,
}

impl DynamicRegionProvider for AnalyticalProvider {
    /// Return a detached analytical callback and copied parameters, or a typed snapshot failure.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(Self {
            snapshot: self.snapshot.clone(),
            score: self
                .score
                .as_ref()
                .map(|score| score.clone_box())
                .transpose()?,
            consider_sampling_box: self.consider_sampling_box,
        }))
    }
    /// Return copied analytical configuration without numerical callback work.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        Ok(self.snapshot.clone())
    }
    /// An analytical region without a score function and a box has no score.
    fn score_is_unavailable(&self) -> bool {
        self.score.is_none() && !self.consider_sampling_box
    }
    /// Evaluate analytical scores, optionally intersecting labels and scores with the proposal box.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let Some(provider) = &mut self.score else {
            // Without a score function the box alone decides, and its score is the region score.
            // Without a box every row is inside and the score is unavailable: NaN.
            return if self.consider_sampling_box {
                classify_box(self.snapshot.sampling_box(), samples)
            } else {
                Ok(RegionClassification {
                    is_inside: Array1::from_elem(samples.nrows(), true),
                    score: Array1::from_elem(samples.nrows(), f64::NAN),
                })
            };
        };
        let mut score = provider.score(samples)?;
        if score.len() != samples.nrows() || score.iter().any(|score| score.is_nan()) {
            return Err(invalid(
                "analytical score callback must return one non-NaN score per row",
            ));
        }
        let mut is_inside = score.mapv(|score| score <= 0.0);
        if self.consider_sampling_box {
            let bounded = classify_box(self.snapshot.sampling_box(), samples)?;
            for row in 0..samples.nrows() {
                is_inside[row] &= bounded.is_inside[row];
                score[row] = score[row].max(bounded.score[row]);
            }
        }
        Ok(RegionClassification { is_inside, score })
    }
}

/// Data-only export. Its process-local source identity cannot recreate executable geometry.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DynamicRegionExport {
    source_snapshot: RegionSnapshotId,
    snapshot: DynamicRegionSnapshot,
}

impl DynamicRegionExport {
    /// Return exported geometry/configuration data without executable callbacks.
    pub fn snapshot(&self) -> &DynamicRegionSnapshot {
        &self.snapshot
    }

    /// Decode and validate JSON metadata without running code or restoring providers.
    pub fn from_json(json: &str) -> RegionResult<Self> {
        let wire: ExportWire = serde_json::from_str(json)
            .map_err(|error| invalid(format!("invalid custom region metadata: {error}")))?;
        let definition = wire
            .snapshot
            .definition
            .map(|definition| {
                RegionDefinition::new(definition.samples, definition.is_inside)?
                    .with_shape_mask(definition.is_shape)
            })
            .transpose()?;
        let mut snapshot = DynamicRegionSnapshot::new(
            wire.snapshot.descriptor,
            wire.snapshot.bounds.checked()?,
            wire.snapshot.sampling_box.checked()?,
            wire.snapshot
                .membership_box
                .map(BoxWire::checked)
                .transpose()?,
            definition,
            wire.snapshot.capabilities,
        )?;
        if let Some(key) = wire.snapshot.complete_dependency_key {
            snapshot = snapshot.with_complete_dependency_key(key)?;
        }
        Ok(Self {
            source_snapshot: wire.source_snapshot,
            snapshot,
        })
    }
}

type RestoreFunction =
    dyn FnMut(&DynamicRegionSnapshot) -> RegionResult<Box<dyn DynamicRegionProvider>>;

/// Explicit native restore functions. The registry never imports or evaluates code named in metadata.
#[derive(Default)]
pub struct RegionRegistry {
    entries: BTreeMap<(String, u32), Box<RestoreFunction>>,
}

impl RegionRegistry {
    /// Construct an empty registry. No implementation can be restored until explicitly registered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one mutable restore callback for a nonempty key and positive version. Reject duplicate entries.
    pub fn register(
        &mut self,
        key: impl Into<String>,
        version: u32,
        restore: impl FnMut(&DynamicRegionSnapshot) -> RegionResult<Box<dyn DynamicRegionProvider>>
        + 'static,
    ) -> RegionResult<()> {
        let key = key.into();
        if key.trim().is_empty() || version == 0 {
            return Err(invalid(
                "registry keys must be nonempty and versions must be positive",
            ));
        }
        match self.entries.entry((key, version)) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(Box::new(restore));
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                Err(invalid("restore registry entry already exists"))
            }
        }
    }

    /// Attempt a registry-dependent restore and validate all declared metadata. Missing or incomplete restore data fails.
    /// Registry authors must reconstruct the actual rule. Matching metadata alone cannot prove callback equivalence.
    pub fn restore(&mut self, export: &DynamicRegionExport) -> RegionResult<DynamicRegion> {
        let RegionRestorePolicy::RequiresRegistry { key, version } =
            &export.snapshot.descriptor.restore
        else {
            return Err(missing("metadata-only restoration"));
        };
        let restore = self
            .entries
            .get_mut(&(key.clone(), *version))
            .ok_or_else(|| missing("registered region restoration"))?;
        let region = DynamicRegion::new(restore(&export.snapshot)?)?;
        if region.snapshot() != export.snapshot() {
            return Err(invalid(
                "restored region metadata differs from its declared snapshot",
            ));
        }
        Ok(region)
    }
}

#[derive(Deserialize)]
struct ExportWire {
    source_snapshot: RegionSnapshotId,
    snapshot: SnapshotWire,
}
#[derive(Deserialize)]
struct SnapshotWire {
    descriptor: RegionDescriptor,
    bounds: BoxWire,
    sampling_box: BoxWire,
    membership_box: Option<BoxWire>,
    definition: Option<DefinitionWire>,
    capabilities: RegionCapabilities,
    complete_dependency_key: Option<String>,
}
#[derive(Deserialize)]
struct BoxWire {
    lower: Array1<f64>,
    upper: Array1<f64>,
}
impl BoxWire {
    /// Validate decoded finite ordered box coordinates and return a numerical box.
    fn checked(self) -> RegionResult<DesignBox> {
        Ok(DesignBox::new(self.lower, self.upper)?)
    }
}
#[derive(Deserialize)]
struct DefinitionWire {
    samples: Array2<f64>,
    is_inside: Array1<bool>,
    is_shape: Array1<bool>,
}

/// Check row alignment and ranking values. Labels remain authoritative; signed infinities are retained.
/// `score_unavailable` accepts NaN scores, which a provider without a score returns.
fn validate_classification(
    result: &RegionClassification,
    rows: usize,
    score_unavailable: bool,
) -> RegionResult<()> {
    if result.is_inside.len() != rows
        || result.score.len() != rows
        || (!score_unavailable && result.score.iter().any(|score| score.is_nan()))
    {
        return Err(invalid(
            "custom classification needs one authoritative label and non-NaN score per row",
        ));
    }
    Ok(())
}

/// Require finite nonnegative physical measure. Return no substitute on arithmetic failure.
fn validate_measure_scalar(value: f64) -> RegionResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(invalid("custom measure must be finite and nonnegative"));
    }
    Ok(())
}

/// Validate exactness declarations, requested estimation policy, actual counts, and uncertainty.
fn validate_measure_estimate(
    result: &MeasureEstimate,
    options: &MeasureOptions,
    capabilities: &RegionCapabilities,
) -> RegionResult<()> {
    if result.seed != options.seed || result.confidence_level != options.confidence_level {
        return Err(invalid(
            "custom measure must use the requested seed and confidence",
        ));
    }
    if result.value.is_none() {
        if result.standard_error.is_some()
            || result.fraction_interval.is_some()
            || result.measure_interval.is_some()
            || result.inside_count.is_some()
            || result.sample_count != 0
            || result.evaluations != 0
            || result.exact
            || result.cache_hit
        {
            return Err(invalid(
                "undefined measure must have absent values and zero work",
            ));
        }
        return Ok(());
    }
    validate_measure_scalar(result.value.unwrap())?;
    let error = result
        .standard_error
        .ok_or_else(|| invalid("defined measure needs a standard error"))?;
    if !error.is_finite() || error < 0.0 {
        return Err(invalid(
            "custom measure uncertainty must be finite and nonnegative",
        ));
    }
    let fraction = result
        .fraction_interval
        .ok_or_else(|| invalid("defined measure needs a fraction interval"))?;
    let interval = result
        .measure_interval
        .ok_or_else(|| invalid("defined measure needs a measure interval"))?;
    if !fraction.0.is_finite()
        || !fraction.1.is_finite()
        || fraction.0 < 0.0
        || fraction.1 > 1.0
        || fraction.0 > fraction.1
        || !interval.0.is_finite()
        || !interval.1.is_finite()
        || interval.0 < 0.0
        || interval.0 > interval.1
    {
        return Err(invalid(
            "custom measure intervals must be ordered and finite",
        ));
    }
    if result.exact {
        let value = result.value.unwrap();
        if !capabilities.exact_measure
            || !options.prefer_exact
            || result.sample_count != 0
            || error != 0.0
            || result.inside_count.is_some()
            || fraction != (1.0, 1.0)
            || interval != (value, value)
            || result.evaluations != 0
        {
            return Err(invalid(
                "custom exact measure has inconsistent capability or evidence",
            ));
        }
    } else if Some(result.sample_count) != options.number_samples
        || result
            .inside_count
            .is_none_or(|inside| inside > result.sample_count)
    {
        return Err(invalid(
            "custom estimate must honor the count and report actual inside evidence",
        ));
    }
    if result.cache_hit && result.evaluations != 0 {
        return Err(invalid("cached measure cannot report new evaluations"));
    }
    check_work(
        result.evaluations,
        options.maximum_membership_rows,
        "custom measure membership evaluations",
    )
}

/// Check sampler dimensions, completion, counts, optional histories, and nonnegative measured duration.
fn validate_sampling_result(
    result: &RegionSamplingResult,
    count: usize,
    dimension: usize,
    options: &RegionSamplingOptions,
) -> RegionResult<()> {
    validate_points(result.samples.view(), dimension)?;
    validate_points(result.padding_samples.view(), dimension)?;
    if result.requested != count
        || result.samples.nrows() > count
        || result.padding_samples.nrows() > options.maximum_padding
        || ((result.termination == RegionSamplingTermination::Complete)
            != (result.samples.nrows() == count))
        || !result.elapsed_seconds.is_finite()
        || result.elapsed_seconds < 0.0
    {
        return Err(invalid(
            "custom sampling returned inconsistent output, completion, or timing evidence",
        ));
    }
    check_work(
        result.attempted_count,
        options.maximum_evaluations,
        "custom sampling membership evaluations",
    )?;
    check_work(
        result.batches,
        options.maximum_batches,
        "custom sampling batches",
    )?;
    if options.retain_history != result.history.is_some() {
        return Err(invalid("custom sampler must honor history retention"));
    }
    if let Some(history) = &result.history {
        let mut previous = (0, 0, 0);
        for record in history {
            if record.accepted < previous.0
                || record.proposals < previous.1
                || record.batches < previous.2
                || record.accepted > result.samples.nrows()
                || record.proposals > result.attempted_count
                || record.batches > result.batches
            {
                return Err(invalid(
                    "custom sampler history must contain aligned cumulative actual counts",
                ));
            }
            previous = (record.accepted, record.proposals, record.batches);
        }
    }
    Ok(())
}

/// Reject a completed proof without a value, or an incomplete proof without an exact status.
fn validate_completion(
    complete: bool,
    has_value: bool,
    status: Option<GeometryStatus>,
) -> RegionResult<()> {
    if complete != has_value || complete == status.is_some() {
        return Err(invalid(
            "custom proof completion, value, and status disagree",
        ));
    }
    Ok(())
}

/// Validate reported actual provider work without assigning fake zero values to absent fields.
fn validate_work(
    work: Option<&DynamicWorkEvidence>,
    policy: &GeometryWorkPolicy,
) -> RegionResult<()> {
    if let Some(work) = work {
        if let Some(cells) = work.geometry_cells {
            check_work(cells, policy.maximum_cells, "custom geometry cells")?;
        }
        if work
            .elapsed_seconds
            .is_some_and(|seconds| !seconds.is_finite() || seconds < 0.0)
        {
            return Err(invalid(
                "custom work duration must be finite and nonnegative",
            ));
        }
    }
    Ok(())
}

/// Construct a typed invalid-input error from an explanatory message.
fn invalid(message: impl Into<String>) -> RegionError {
    RegionError::InvalidInput(message.into())
}

/// Construct a typed unavailable result for an absent explicit provider.
fn missing(operation: &str) -> RegionError {
    unavailable(
        GeometryStatus::CapabilityUnavailable,
        format!("custom region has no available {operation} provider"),
    )
}
