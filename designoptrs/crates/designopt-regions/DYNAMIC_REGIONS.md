# Native custom and analytical regions

`DynamicRegion` retains a custom mathematical rule inside the owned `Region` enum.
It supports native Rust callbacks without a Python runtime.
Providers and cut payloads are `Send + Sync`, so a `Region` and a `RegionCut` can cross threads.
Each callback executes on a detached working copy.
Cloned regions retain the earlier geometry and evidence.

This interface does not convert custom geometry into a box or convex hull.
Each optional operation requires an explicit provider or a documented generic algorithm.
A missing proof never becomes successful containment or convergence.

## Frozen geometry and mutable execution

Implement `DynamicRegionProvider` for the state that owns the custom region rule.
Three methods are required:

- `clone_box` returns an independently mutable provider copy, or a typed failure.
- `config_snapshot` returns copied `DynamicRegionSnapshot` data, or a typed failure.
- `classify` returns one authoritative membership label and ranking score per input row.

`DynamicRegion::new` validates the original and detached configuration snapshots.
It rejects a clone that changes the declared snapshot.
The wrapper then retains the detached provider behind `Arc`.
Atomic reference counting, abbreviated `Arc`, shares ownership of immutable retained state, also between threads.
The wrapper never calls mutable numerical operations on that retained provider.

Each numerical operation obtains another detached provider copy.
Geometry-changing operations freeze a separate returned provider.
Ordinary `DynamicRegion::clone` shares only the frozen snapshot and frozen provider.
The clone operation itself does not execute user callbacks and cannot fail.
Later numerical operations can report a failed provider clone through `RegionResult`.

The provider author must detach every mutable value that affects mathematical behavior.
This includes model parameters, callback captures, geometry arrays, and opaque update data.
Sharing immutable code and immutable arrays is valid.
A shallow clone of shared mutable geometry is invalid.
Generic Rust `Clone` or Python `deepcopy` does not prove that callback captures are detached.

Mutable numerical caches are allowed during a working operation.
Unrecorded external state must not change an earlier region's membership or decisions.
A model revision that changes the rule requires a new frozen region.
Query results must describe the same frozen rule regardless of callback invocation count.

An observational error sink can be shared when it cannot affect mathematical behavior.
For example, a Python adapter can retain its original exception outside the region.
`provider_as_any` also permits checked provider inspection for observational error recovery.
Do not use that accessor to mutate retained logical geometry through interior mutability.
The native crate has no Python dependency and performs no lifetime erasure or unsafe conversion.

## Threads

`DynamicRegionProvider`, `DynamicCutPayload`, and `AnalyticalScoreProvider` require `Send + Sync`.
A worker thread can therefore receive a frozen region, return one in a result, or share one with other threads.
The wrapper reads the retained provider only through `&self`: `clone_box`, `config_snapshot`, and `score_is_unavailable`.
Every mutable operation runs on a detached working copy, on the thread that asks for the operation.
A native Rust provider with owned data meets the bounds without extra work.
Use `Arc` and atomic or mutex-guarded values for state that copies share, such as an observational event sink.

Some callbacks can run only on one thread, the owner thread. Examples are host-language callbacks in the bindings.
Their provider keeps the host state on the owner thread and holds only a thread-safe handle to it.
A query on another thread returns `CallbackFailure` and runs no host code.
The provider must not block that thread or run the callback there.
A parallel loop therefore runs such regions on the calling thread only, or rejects them.
`Region` is `Send` but not `Sync`, because planar and corner regions keep single-thread caches.
A thread that needs a region of its own uses a clone.

## Snapshot data and membership certificates

Construct metadata through these checked interfaces:

```rust
let descriptor = RegionDescriptor::new(
    "example.disk",
    1,
    serde_json::json!({"radius": 0.75}),
)?;
let snapshot = DynamicRegionSnapshot::new(
    descriptor,
    domain,
    proposal_box,
    certified_membership_box,
    optional_definition,
    capabilities,
)?;
```

The declared domain has finite positive coordinate widths.
The proposal box has the same dimension and lies inside that domain.
Fixed proposal coordinates are valid.
Retained evidence contains finite points with one sample per row.
`RegionDefinition` validates aligned membership and shape masks.

The optional membership box certifies that every accepted point lies inside it.
It has the local region dimension, but can extend outside the declared domain.
An absent certificate is `None`.
Declared bounds and proposal bounds do not imply this certificate.
Classification rejects returned inside labels that contradict a supplied certificate.
Finite query checks cannot establish the certificate for unsampled points.
The provider owns that whole-set mathematical claim.

`bounds`, `sampling_box`, `membership_box`, and `definition` return frozen references.
`with_evidence` classifies copied finite rows without refitting the custom geometry.
It changes retained diagnostics only.
An earlier clone retains its earlier evidence.

`RegionSnapshotId` identifies one frozen geometry within the current process.
Clones retain it, and returned geometry updates receive new identities.
Diagnostic evidence attachment preserves the geometry identity.
This identity is not a portable equality proof or a complete cache key.

## Explicit capabilities

`RegionCapabilities::default()` declares every optional capability unavailable.
Its independent fields have these meanings:

- `sampling` enables the custom direct sampling provider.
- `rejection_sampling` permits generic rejection within the proposal box.
- `exact_measure` enables the exact ambient measure provider.
- `measure` enables the provider that returns a full `MeasureEstimate`.
- `initialize` enables construction through the custom rule from a local box.
- `growth` enables actual custom geometry expansion.
- `trimming` enables custom proposals and custom application.
- `geometry_change` enables a named normalized geometry comparison.
- `containment` enables a whole-set containment proof.
- `exact_proposal_masks` declares exact masks independent of previously applied cuts.

`exact_proposal_masks` requires `trimming` and defaults to false.
Keep it false when fitting can change more membership labels than the proposal mask predicts.
Component optimization then needs actual trial geometry to rank a proposal.

`require_component_capabilities` checks initialization, growth, trimming, comparison, and containment.
It also requires total-measure support.
That support can be an explicit provider or a certified finite box for generic estimation.
Sampling capability checks depend on the selected sampling strategy.
A query-only analytical region fails component capability validation.

Classification accepts finite input rows with exactly the local coordinate count.
It rejects output length mismatches and NaN ranking scores.
Signed infinite ranking scores remain available.
Membership labels remain authoritative; the wrapper does not derive general custom labels from scores.

## Analytical query construction

`analytical_region` creates actual score-defined geometry.
Implement `AnalyticalScoreProvider` with explicit detached cloning and a mutable score callback.
Capture score parameters in that provider and declare their configuration in the descriptor.
The following statements use a surrounding function that returns `RegionResult<()>`.

```rust
use designopt_core::DesignBox;
use designopt_regions::{
    AnalyticalScoreProvider, RegionDescriptor, RegionResult, analytical_region,
};
use ndarray::{Array1, ArrayView2, array};

#[derive(Clone)]
struct DiskScore {
    radius: f64,
}

impl AnalyticalScoreProvider for DiskScore {
    /// Copy the owned radius into independent callback state.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return radial signed scores for finite two-column rows.
    fn score(&mut self, points: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        Ok(Array1::from_shape_fn(points.nrows(), |row| {
            points[[row, 0]].hypot(points[[row, 1]]) - self.radius
        }))
    }
}

let region = analytical_region(
    RegionDescriptor::new("example.disk", 1, serde_json::json!({"radius": 2.0}))?,
    DesignBox::new(array![-0.5, -0.5], array![0.5, 0.5])?,
    None,
    false,
    Some(Box::new(DiskScore { radius: 2.0 })),
)?;
let result = region.classify(array![[1.5, 0.0], [1.5, 1.5]].view())?;
assert_eq!(result.is_inside, array![true, false]);
assert!(region.membership_box().is_none());
```

The function inputs are descriptor, domain, optional sampling bounds, box-check flag, and score provider.
Sampling bounds are clipped to the domain.
An empty intersection or a dimension mismatch is invalid.
An omitted score accepts every row before optional box intersection.
Without a score and without a box, the score is NaN, which means unavailable, as in DesignOptPy. A score-dependent family operation then raises an error. Membership is unaffected.
Nonpositive analytical scores mean inside.
Other NaN scores are invalid, and signed infinities are retained.

With `consider_sampling_box=true`, membership intersects the score-defined set with the clipped proposal box.
The returned ranking score is the maximum of analytical and box scores.
The proposal box then also certifies outer membership bounds.

With `consider_sampling_box=false`, the score alone controls membership.
Accepted points can lie outside the declared domain.
The constructor then supplies no membership certificate.
Declared bounds still guide proposal generation.

The analytical constructor declares proposal-restricted rejection sampling only.
It supplies no growth, initialization, trimming, measure, comparison, or containment provider.
Those operations remain unavailable.
A factory returning an existing box or hull does not implement analytical membership.

## Sampling and actual work

`DynamicRegion::sample` calls only the explicit direct sampler.
It receives the supplied native random generator and the complete sampling options.
The result contains finite accepted rows, optional rejected padding, actual work, and termination.
A partial result cannot report complete termination.
Optional histories contain cumulative actual counts.

The wrapper independently classifies accepted and padding rows against frozen membership.
It adds those verification rows to `attempted_count` and retained history.
The proposal cap includes both provider and wrapper membership work.
Provider implementations should reserve up to `count + maximum_padding` rows for validation.
If actual validation cannot fit the remaining cap, the wrapper returns `WorkLimit` before that work.
The returned elapsed time measures the complete wrapper sampling call.

The integration sampler dispatches generic rejection only when `rejection_sampling` is declared.
That algorithm samples the region's intersection with its proposal box.
It samples the whole region only when the proposal box contains every member.
Unrestricted analytical membership does not supply that guarantee.
A named hit-and-run request needs complete custom line geometry or a matching explicit provider.
An envelope alone cannot replace that geometry.

Randomness and work inside custom callbacks remain the provider author's responsibility.
Use the supplied generator instead of hidden global random state.
Honor applicable caps before work.
Return actual counts rather than estimated or invented totals.

## Measures, growth, and proofs

`exact_measure` returns `None` when exact geometry is not available.
An exact measure must be finite and nonnegative.
The provider must report unrepresentable positive measures as unavailable, rather than false zero.

The full `measure` provider returns `MeasureEstimate`.
It must preserve the requested seed and estimation sample count.
The wrapper validates uncertainty, inside counts, work caps, and exactness declarations.
An exact estimate requires the exact-measure capability and exact evidence.
An estimated zero does not prove an empty region.

Generic ambient measure estimation needs a certified containing box.
Sampling an uncertified proposal box estimates only its intersection with the region.
Proposal-box volume is not an exact custom-region measure.

Initialization receives a contained local box and returns actual custom geometry.
Expansion receives a finite nonnegative domain-relative rate.
Both return a separate provider and preserve the declared domain and implementation identity.
Increasing proposal bounds alone does not establish growth of the mathematical set.

`DynamicGeometryEvidence` records completion, optional change, exact unavailable status, and metric name.
Completed change is finite and nonnegative.
Provider numerical tolerance is optional.
`DynamicSubsetEvidence` records a completed whole-set Boolean decision or an unavailable status.
Both records can contain optional actual `DynamicWorkEvidence`.
Absent counters mean unreported or inapplicable work, not zero.
The wrapper checks provided counters against applicable geometry policies.

A provider-defined metric does not imply native convex Hausdorff distance.
No native solver tolerance or native work is fabricated for callback calculations.
Finite sample agreement cannot establish whole-set containment.
The provider owns the mathematical assumptions and limitations of its proof method.
The wrapper validates the interface and output consistency; it cannot verify arbitrary callback mathematics.

## Opaque custom trimming descriptions

Custom proposals return a removal mask, diagnostic metadata, and `DynamicCutPayload`.
Each payload implements fallible detached cloning and checked native type inspection through `as_any`.
The wrapper clones the payload before retention and again before application.
It attaches the exact source snapshot identity and declared implementation.
Application rejects stale and foreign descriptions.

`apply_trimmings` passes all selected descriptions to the provider in one call.
It does not reduce combined descriptions to the first cut or infer planar geometry.
`trial=true` requests separate ranking geometry.
The selected proposal must also be applied with `trial=false` when final behavior can differ.
The integration layer verifies post-update containment through the custom proof provider.
Without that proof, a trimming update cannot be certified safe.

Payload serialization exports diagnostic metadata and origin only.
It exports no executable payload or callback.

## Metadata export and explicit restoration

`DynamicRegion` implements `Serialize` through `export_metadata`.
Its output includes copied bounds, evidence, capabilities, descriptor, and source identity.
An export holds data only: it contains no provider object, executable closure, or opaque cut payload.
There is no general `Deserialize` implementation for executable regions.

`DynamicRegionExport::from_json` validates metadata without running callbacks.

Descriptors default to `RegionRestorePolicy::MetadataOnly`.
An explicit registry dependency uses this checked configuration:

```rust
let descriptor = descriptor.with_restore_policy(
    RegionRestorePolicy::RequiresRegistry {
        key: "example.disk.restore".to_string(),
        version: 1,
    },
)?;
```

`RegionRegistry::register` associates a nonempty key and positive version with a native restore callback.
Duplicate entries are invalid.
`RegionRegistry::restore` requires that entry and validates the reconstructed declared snapshot.
It returns a new frozen geometry identity.
Missing entries, insufficient data, or mismatching metadata fail explicitly.
Metadata never names code that the registry imports or executes automatically.

A registered restore function must reconstruct the actual mathematical rule.
Matching metadata cannot prove equivalence of arbitrary callback code.
Registry availability therefore does not guarantee restoration of historical geometry.

## Cache dependencies and errors

`with_complete_dependency_key` accepts an explicit nonempty complete geometry/dependency revision key.
`cache_dependency_key` returns that key, or `None` by default.
A key must cover every external dependency that can affect membership and operation decisions.
Update it when that geometry or a dependency changes.
Display names, provider addresses, proposal bounds, and process-local snapshot identities are insufficient.
Family consumers disable geometry-dependent reuse when no complete key is available.

`InvalidInput` reports invalid dimensions, output alignment, counts, identity, or configuration.
`CallbackFailure { operation, message }` preserves provider clone, snapshot, and callback failures.
Providers should use that variant for callback exceptions.
`GeometryUnavailable` retains the specific status of an incomplete geometric operation.
An absent provider uses `CapabilityUnavailable`.
Configured work limits use `WorkLimit`.
These conditions never become zero measure, no-op growth, false emptiness, or successful proof.
Rust callback panics are not converted into numerical results.

## Behavior evidence and change notes

The owned `tests/dynamic_region_behavior.rs` fixtures exercise native nonlinear geometry without Python.
They cover outside-domain analytical queries, retained clones, actual growth and initialization, and evidence.
They also cover opaque cut origins, sampling and area, comparison evidence, failures, and registry-dependent export.
Growth mutates its working provider, and cut application consumes its mutable description.
Repeated history and trial assertions therefore check actual detachment behavior.
Focused tests validate these behaviors; they do not establish full source parity.

This addition introduces the frozen dynamic-region contract and analytical query constructor.
The regions integration owner maintains enum exports, consumer changes, and the component CHANGELOG.
The Python integration owner maintains Python adapters and their release notes.
