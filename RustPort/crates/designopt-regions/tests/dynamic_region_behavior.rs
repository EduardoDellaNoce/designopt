//! Native nonlinear regions preserve membership, retained history, custom cuts, and truthful availability.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::any::Any;
use std::cell::Cell;
use std::f64::consts::PI;
use std::time::Instant;

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;

/// Return the fixed square domain containing all fixture disks.
fn disk_domain() -> DesignBox {
    DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap()
}

/// Independent mathematical state for a centered disk intersected with x <= limit.
#[derive(Clone)]
struct DiskProvider {
    radius: f64,
    limit: f64,
    scratch_calls: usize,
}

impl DiskProvider {
    /// Construct a positive disk of radius at most two with no active vertical cut.
    fn new(radius: f64) -> Self {
        assert!(radius > 0.0 && radius <= 2.0);
        Self {
            radius,
            limit: 2.0,
            scratch_calls: 0,
        }
    }

    /// Return the exact area of the disk left of a nonnegative vertical support limit.
    fn area(&self) -> f64 {
        if self.limit >= self.radius {
            return PI * self.radius * self.radius;
        }
        let ratio = self.limit / self.radius;
        self.radius * self.radius * (PI / 2.0 + ratio.asin())
            + self.limit * (self.radius * self.radius - self.limit * self.limit).sqrt()
    }
}

/// An opaque cut whose detached copies own their complete numerical state.
#[derive(Clone)]
struct VerticalCut(Cell<Option<f64>>);

impl DynamicCutPayload for VerticalCut {
    /// Return an independent numerical cut payload.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        Ok(Box::new(self.clone()))
    }
    /// Expose this owned native payload for checked type recovery.
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl DynamicRegionProvider for DiskProvider {
    /// Copy radius, support limit, and mutable callback scratch state without aliases.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return complete copied disk configuration and explicit native capabilities.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        let descriptor = RegionDescriptor::new(
            "fixture.disk",
            1,
            json!({"radius":self.radius,"limit":self.limit}),
        )?
        .with_restore_policy(RegionRestorePolicy::RequiresRegistry {
            key: "fixture.disk.restore".into(),
            version: 1,
        })?;
        DynamicRegionSnapshot::new(
            descriptor,
            disk_domain(),
            disk_domain(),
            Some(disk_domain()),
            None,
            RegionCapabilities {
                sampling: true,
                rejection_sampling: true,
                exact_measure: true,
                measure: true,
                initialize: true,
                growth: true,
                trimming: true,
                geometry_change: true,
                containment: true,
                exact_proposal_masks: true,
            },
        )
    }

    /// Classify finite two-column rows by the disk equation and the vertical support limit.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.scratch_calls += 1;
        let score = Array1::from_shape_fn(samples.nrows(), |row| {
            (samples[[row, 0]].hypot(samples[[row, 1]]) - self.radius)
                .max(samples[[row, 0]] - self.limit)
        });
        Ok(RegionClassification {
            is_inside: score.mapv(|value| value <= 0.0),
            score,
        })
    }

    /// Draw uniform square proposals and retain disk members with actual counts and bounded work.
    fn sample(
        &mut self,
        count: usize,
        rng: &mut dyn RngCore,
        options: &RegionSamplingOptions,
    ) -> RegionResult<RegionSamplingResult> {
        let start = Instant::now();
        let mut rows = Vec::new();
        let mut padding = Vec::new();
        let mut attempts = 0;
        let mut termination = RegionSamplingTermination::Complete;
        let mut history = options.retain_history.then(Vec::new);
        while rows.len() / 2 < count {
            if options
                .maximum_proposals
                .is_some_and(|maximum| attempts >= maximum)
            {
                termination = RegionSamplingTermination::ProposalLimit;
                break;
            }
            if options
                .maximum_batches
                .is_some_and(|maximum| attempts >= maximum)
            {
                termination = RegionSamplingTermination::BatchLimit;
                break;
            }
            let x: f64 = rng.random_range(-self.radius..=self.radius);
            let y: f64 = rng.random_range(-self.radius..=self.radius);
            attempts += 1;
            if x.hypot(y) <= self.radius && x <= self.limit {
                rows.extend([x, y]);
            } else if padding.len() / 2 < options.maximum_padding {
                padding.extend([x, y]);
            }
            if let Some(history) = &mut history {
                history.push(RegionSamplingRecord {
                    accepted: rows.len() / 2,
                    proposals: attempts,
                    batches: attempts,
                });
            }
        }
        Ok(RegionSamplingResult {
            samples: Array2::from_shape_vec((rows.len() / 2, 2), rows).unwrap(),
            padding_samples: Array2::from_shape_vec((padding.len() / 2, 2), padding).unwrap(),
            requested: count,
            attempted_count: attempts,
            batches: attempts,
            direction_draws: 0,
            termination,
            history,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        })
    }

    /// Return exact disk-segment area with no model or sampling work.
    fn exact_measure(&mut self, _policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(Some(self.area()))
    }

    /// Return the exact area with explicitly exact evidence and the requested seed.
    fn measure(
        &mut self,
        options: &MeasureOptions,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<MeasureEstimate> {
        Ok(MeasureEstimate {
            value: Some(self.area()),
            sample_count: 0,
            evaluations: 0,
            seed: options.seed,
            standard_error: Some(0.0),
            exact: true,
            inside_count: None,
            confidence_level: options.confidence_level,
            fraction_interval: Some((1.0, 1.0)),
            measure_interval: Some((self.area(), self.area())),
            cache_hit: false,
        })
    }

    /// Initialize a centered inscribed disk from symmetric positive-width local box bounds.
    fn initialize_from_box(
        &mut self,
        initial: &DesignBox,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        if (0..2).any(|j| initial.lower()[j] != -initial.upper()[j] || initial.upper()[j] <= 0.0) {
            return Err(RegionError::InvalidInput(
                "disk fixture initialization needs a centered positive box".into(),
            ));
        }
        self.radius = initial.upper()[0].min(initial.upper()[1]);
        self.limit = 2.0;
        Ok(Box::new(self.clone()))
    }

    /// Increase the radius by rate times domain width and keep the disk within its declared square.
    fn expanded(
        &mut self,
        rate: f64,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.radius = (self.radius + 4.0 * rate).min(2.0);
        Ok(Box::new(self.clone()))
    }

    /// Propose a vertical support cut through x=0, retaining its opaque mathematical description.
    fn propose_trimming(
        &mut self,
        samples: ArrayView2<'_, f64>,
        _target: usize,
        _keep: ArrayView1<'_, bool>,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        Ok(vec![DynamicTrimmingProposal {
            removal: samples.column(0).mapv(|x| x > 0.0),
            metadata: json!({"vertical_support":0.0}),
            payload: Box::new(VerticalCut(Cell::new(Some(0.0)))),
        }])
    }

    /// Apply all matching support cuts together on detached state. Labels do not replace the disk equation.
    fn apply_trimmings(
        &mut self,
        _samples: ArrayView2<'_, f64>,
        _retained: ArrayView1<'_, bool>,
        payloads: &[Box<dyn DynamicCutPayload>],
        _trial: bool,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        let mut result = self.clone();
        for payload in payloads {
            let cut = payload
                .as_any()
                .downcast_ref::<VerticalCut>()
                .ok_or_else(|| RegionError::InvalidInput("foreign disk cut payload".into()))?;
            let limit = cut.0.take().ok_or_else(|| RegionError::CallbackFailure {
                operation: "apply_trimmings".into(),
                message: "mutable cut description was already consumed".into(),
            })?;
            result.limit = result.limit.min(limit);
        }
        Ok(Box::new(result))
    }

    /// Compare uncut concentric disks by their normalized radial boundary displacement.
    fn geometry_change(
        &mut self,
        current: &Region,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        let other = current
            .as_dynamic()
            .and_then(|region| region.provider_as_any().downcast_ref::<Self>())
            .ok_or_else(|| {
                RegionError::InvalidInput("disk metric requires another disk provider".into())
            })?;
        if self.limit < self.radius || other.limit < other.radius {
            return Err(RegionError::GeometryUnavailable {
                status: GeometryStatus::CapabilityUnavailable,
                message: "radial metric does not cover clipped disks".into(),
            });
        }
        Ok(DynamicGeometryEvidence {
            change: Some((self.radius - other.radius).abs() / 4.0),
            complete: true,
            status: None,
            metric: "concentric disk radial displacement / domain width".into(),
            work: Some(DynamicWorkEvidence {
                callback_calls: Some(1),
                ..DynamicWorkEvidence::default()
            }),
            numerical_tolerance: None,
        })
    }

    /// Prove concentric disk containment using radius and exact vertical support for nonnegative limits.
    fn geometry_subset_evidence(
        &mut self,
        container: &Region,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        let other = container
            .as_dynamic()
            .and_then(|region| region.provider_as_any().downcast_ref::<Self>())
            .ok_or_else(|| {
                RegionError::InvalidInput("disk proof requires another disk provider".into())
            })?;
        assert!(self.limit >= 0.0 && other.limit >= 0.0);
        Ok(DynamicSubsetEvidence {
            is_subset: Some(
                self.radius <= other.radius && self.radius.min(self.limit) <= other.limit,
            ),
            complete: true,
            status: None,
            method: "concentric radius and vertical support".into(),
            work: None,
        })
    }
}

/// A score provider whose mutable scratch state is copied rather than shared.
#[derive(Clone)]
struct RadialScore {
    radius: f64,
    calls: usize,
}
impl AnalyticalScoreProvider for RadialScore {
    /// Copy mathematical parameters and mutable scratch state without aliases.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Return signed radial membership scores for finite two-column sample rows.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        self.calls += 1;
        Ok(Array1::from_shape_fn(samples.nrows(), |row| {
            samples[[row, 0]].hypot(samples[[row, 1]]) - self.radius
        }))
    }
}

/// Construct query-only analytical disk membership in a smaller proposal domain.
fn analytical_disk(consider_box: bool) -> DynamicRegion {
    analytical_region(
        RegionDescriptor::new("fixture.analytical.disk", 1, json!({"radius":2.0})).unwrap(),
        DesignBox::new(array![-0.5, -0.5], array![0.5, 0.5]).unwrap(),
        None,
        consider_box,
        Some(Box::new(RadialScore {
            radius: 2.0,
            calls: 0,
        })),
    )
    .unwrap()
}

/// Analytical membership remains nonlinear and can accept outside declared bounds when box checks are disabled.
#[test]
fn analytical_membership_preserves_outside_domain_queries() {
    let unbounded_certificate = analytical_disk(false);
    let clipped = analytical_disk(true);
    let points = array![[1.5, 0.0], [1.5, 1.5], [0.0, 0.0]];
    assert_eq!(
        unbounded_certificate
            .classify(points.view())
            .unwrap()
            .is_inside,
        array![true, false, true]
    );
    assert_eq!(
        clipped.classify(points.view()).unwrap().is_inside,
        array![false, false, true]
    );
    assert!(unbounded_certificate.membership_box().is_none());
    assert!(clipped.membership_box().is_some());
    let mixed = [
        Region::Dynamic(unbounded_certificate),
        Region::BoundingBox(BoundingBoxRegion::new(disk_domain()).unwrap()),
    ];
    assert!(!mixed[0].classify(points.view()).unwrap().is_inside[1]);
    assert!(mixed[1].classify(points.view()).unwrap().is_inside[1]);
}

/// Separate growth and attached evidence cannot change earlier cloned mathematical geometry or evidence.
#[test]
fn retained_clones_preserve_geometry_after_growth_and_evidence() {
    let original = DynamicRegion::new(Box::new(DiskProvider::new(0.5))).unwrap();
    let retained = original.clone();
    let grown = original
        .expanded(0.1, &GeometryWorkPolicy::default())
        .unwrap();
    let points = array![[0.8, 0.0], [0.0, 0.0], [0.8, 0.8]];
    assert_eq!(
        retained.classify(points.view()).unwrap().is_inside,
        array![false, true, false]
    );
    assert_eq!(
        grown.classify(points.view()).unwrap().is_inside,
        array![true, true, false]
    );
    assert_ne!(retained.snapshot_id(), grown.snapshot_id());
    let evidence = grown.with_evidence(points.view()).unwrap();
    assert_eq!(
        evidence.definition().unwrap().is_inside(),
        &array![true, true, false]
    );
    assert!(grown.definition().is_none());
    assert!(retained.definition().is_none());
    assert_eq!(
        retained.classify(points.view()).unwrap().is_inside,
        array![false, true, false]
    );
    let initialized = grown
        .initialize_from_box(
            &DesignBox::new(array![-0.25, -0.25], array![0.25, 0.25]).unwrap(),
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
    assert!(
        !initialized
            .classify(array![[0.4, 0.0]].view())
            .unwrap()
            .is_inside[0]
    );
    assert!(grown.classify(array![[0.4, 0.0]].view()).unwrap().is_inside[0]);
}

/// Opaque descriptions remain reusable across detached trial/final copies and reject stale or foreign origins.
#[test]
fn opaque_trimming_cuts_preserve_their_frozen_origin() {
    let region = DynamicRegion::new(Box::new(DiskProvider::new(1.0))).unwrap();
    let points = array![[-0.5, 0.0], [0.5, 0.0], [0.0, 0.8]];
    let keep = array![true, false, true];
    let policy = GeometryWorkPolicy::default();
    let proposal = region
        .propose_trimming(points.view(), 1, keep.view(), &policy)
        .unwrap()
        .remove(0);
    let RegionCut::Dynamic(cut) = proposal.cut else {
        panic!("expected custom cut");
    };
    let trial = region
        .apply_trimming(points.view(), keep.view(), &cut, true, &policy)
        .unwrap();
    let final_region = region
        .apply_trimming(points.view(), keep.view(), &cut, false, &policy)
        .unwrap();
    assert_eq!(trial.classify(points.view()).unwrap().is_inside, keep);
    assert_eq!(
        final_region.classify(points.view()).unwrap().is_inside,
        keep
    );
    assert!(
        region
            .classify(points.view())
            .unwrap()
            .is_inside
            .iter()
            .all(|inside| *inside)
    );
    assert!(
        final_region
            .geometry_is_subset(&Region::Dynamic(region.clone()), &policy)
            .unwrap()
    );
    assert!(matches!(
        final_region.apply_trimming(points.view(), keep.view(), &cut, false, &policy),
        Err(RegionError::InvalidInput(_))
    ));
    let unrelated = DynamicRegion::new(Box::new(DiskProvider::new(1.0))).unwrap();
    assert!(
        unrelated
            .apply_trimming(points.view(), keep.view(), &cut, false, &policy)
            .is_err()
    );
    let exported = serde_json::to_value(&cut).unwrap();
    assert_eq!(exported["executable_in_export"], false);
    assert!(exported.get("payload").is_none());
}

/// Actual native providers return validated samples, exact area, and named geometric proof evidence.
#[test]
fn native_nonlinear_providers_supply_real_sampling_measure_and_comparison() {
    let region = DynamicRegion::new(Box::new(DiskProvider::new(1.0))).unwrap();
    region.require_component_capabilities().unwrap();
    let policy = GeometryWorkPolicy::default();
    let estimate = region.measure(&MeasureOptions::default(), &policy).unwrap();
    assert!(estimate.exact);
    assert!((estimate.value.unwrap() - PI).abs() < 1e-12);
    let options = RegionSamplingOptions {
        maximum_proposals: Some(1000),
        maximum_batches: Some(1000),
        maximum_padding: 3,
        retain_history: true,
        ..RegionSamplingOptions::default()
    };
    let sampled = region
        .sample(12, &mut ChaCha8Rng::seed_from_u64(42), &options)
        .unwrap();
    assert_eq!(sampled.termination, RegionSamplingTermination::Complete);
    assert_eq!(sampled.samples.nrows(), 12);
    assert!(
        region
            .classify(sampled.samples.view())
            .unwrap()
            .is_inside
            .iter()
            .all(|inside| *inside)
    );
    assert!(sampled.attempted_count >= 24);
    assert_eq!(
        sampled.history.as_ref().unwrap().last().unwrap().proposals,
        sampled.attempted_count
    );
    let grown = Region::Dynamic(region.expanded(0.1, &policy).unwrap());
    let evidence = region.geometry_change(&grown, &policy).unwrap();
    assert!((evidence.change.unwrap() - 0.1).abs() < 1e-12);
    assert!(evidence.complete);
    assert!(evidence.numerical_tolerance.is_none());
    assert!(evidence.work.unwrap().geometry_cells.is_none());
}

/// Query-only analytical providers cannot report fabricated growth, total measure, or containment proof success.
#[test]
fn missing_capabilities_remain_unavailable() {
    let region = analytical_disk(false);
    let policy = GeometryWorkPolicy::default();
    assert!(region.exact_measure(&policy).unwrap().is_none());
    for error in [
        region.expanded(0.1, &policy).unwrap_err(),
        region
            .measure(&MeasureOptions::default(), &policy)
            .unwrap_err(),
        region
            .geometry_change(&Region::Dynamic(region.clone()), &policy)
            .unwrap_err(),
        region
            .geometry_is_subset(&Region::Dynamic(region.clone()), &policy)
            .unwrap_err(),
    ] {
        assert!(matches!(
            error,
            RegionError::GeometryUnavailable {
                status: GeometryStatus::CapabilityUnavailable,
                ..
            }
        ));
    }
    assert!(region.require_component_capabilities().is_err());
    assert!(region.cache_dependency_key().is_none());
}

#[derive(Clone, Copy)]
enum Fault {
    Clone,
    ChangedClone,
    Snapshot,
    Classification,
    MisalignedClassification,
}
#[derive(Clone)]
struct FaultProvider {
    fault: Fault,
}
impl DynamicRegionProvider for FaultProvider {
    /// Return a detached provider or the configured typed clone failure.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        if matches!(self.fault, Fault::Clone) {
            return Err(RegionError::CallbackFailure {
                operation: "clone_box".into(),
                message: "fixture failure".into(),
            });
        }
        if matches!(self.fault, Fault::ChangedClone) {
            return Ok(Box::new(Self {
                fault: Fault::MisalignedClassification,
            }));
        }
        Ok(Box::new(self.clone()))
    }
    /// Return valid copied query metadata or the configured typed snapshot failure.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        if matches!(self.fault, Fault::Snapshot) {
            return Err(RegionError::CallbackFailure {
                operation: "config_snapshot".into(),
                message: "fixture failure".into(),
            });
        }
        DynamicRegionSnapshot::new(
            RegionDescriptor::new(
                "fixture.fault",
                1,
                json!({"changed_clone":matches!(self.fault, Fault::ChangedClone)}),
            )?,
            disk_domain(),
            disk_domain(),
            None,
            None,
            RegionCapabilities::default(),
        )
    }
    /// Return a typed callback failure or intentionally malformed row alignment for boundary validation.
    fn classify(&mut self, _samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        if matches!(self.fault, Fault::Classification) {
            return Err(RegionError::CallbackFailure {
                operation: "classify".into(),
                message: "fixture failure".into(),
            });
        }
        Ok(RegionClassification {
            is_inside: array![true, true],
            score: array![0.0],
        })
    }
}

/// Clone, configuration, and callback failures propagate; malformed callback output never becomes successful geometry.
#[test]
fn snapshot_and_callback_failures_remain_failures() {
    for fault in [Fault::Clone, Fault::Snapshot, Fault::ChangedClone] {
        assert!(matches!(
            DynamicRegion::new(Box::new(FaultProvider { fault })),
            Err(RegionError::CallbackFailure { .. })
        ));
    }
    let callback = DynamicRegion::new(Box::new(FaultProvider {
        fault: Fault::Classification,
    }))
    .unwrap();
    assert!(
        matches!(callback.classify(array![[0.0, 0.0]].view()), Err(RegionError::CallbackFailure { operation, .. }) if operation == "classify")
    );
    let malformed = DynamicRegion::new(Box::new(FaultProvider {
        fault: Fault::MisalignedClassification,
    }))
    .unwrap();
    assert!(matches!(
        malformed.classify(array![[0.0, 0.0]].view()),
        Err(RegionError::InvalidInput(_))
    ));
}

/// Metadata round-trips without executables. Only an explicitly registered schema can attempt checked restoration.
#[test]
fn metadata_export_requires_explicit_registry_restoration() {
    let region = DynamicRegion::new(Box::new(DiskProvider::new(0.75))).unwrap();
    let export = region.export_metadata();
    let json = serde_json::to_string(&export).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["executable_in_export"], false);
    assert_eq!(value["portable_restore"], false);
    assert_eq!(
        value["snapshot"]["descriptor"]["restore"]["key"],
        "fixture.disk.restore"
    );
    assert!(value.get("provider").is_none());
    let decoded = DynamicRegionExport::from_json(&json).unwrap();
    assert_eq!(decoded.snapshot(), export.snapshot());
    let mut registry = RegionRegistry::new();
    assert!(matches!(
        registry.restore(&decoded),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::CapabilityUnavailable,
            ..
        })
    ));
    registry
        .register("fixture.disk.restore", 1, |snapshot| {
            let config = &snapshot.descriptor().configuration;
            Ok(Box::new(DiskProvider {
                radius: config["radius"].as_f64().unwrap(),
                limit: config["limit"].as_f64().unwrap(),
                scratch_calls: 0,
            }))
        })
        .unwrap();
    let restored = registry.restore(&decoded).unwrap();
    let points = array![[0.5, 0.5], [0.6, 0.6]];
    assert_eq!(
        restored.classify(points.view()).unwrap(),
        region.classify(points.view()).unwrap()
    );
    assert_ne!(restored.snapshot_id(), region.snapshot_id());
    let mut invalid_export = value;
    invalid_export["executable_in_export"] = json!(true);
    assert!(DynamicRegionExport::from_json(&invalid_export.to_string()).is_err());
}

/// Validation membership work cannot exceed the sampler cap, and invalid input cannot bypass provider boundaries.
#[test]
fn provider_boundaries_enforce_work_and_numerical_contracts() {
    // Share only an observational counter. Every callback records entry, including
    // snapshot preparation, so invalid controls must fail before provider work.
    #[derive(Clone)]
    struct ObservedMeasure(std::rc::Rc<Cell<usize>>);
    impl DynamicRegionProvider for ObservedMeasure {
        /// Copy the numerical provider holder and count this callback entry.
        fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
            self.0.set(self.0.get() + 1);
            Ok(Box::new(self.clone()))
        }
        /// Return the disk fixture's finite geometry metadata and explicit measure capability.
        fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
            self.0.set(self.0.get() + 1);
            DiskProvider::new(1.0).config_snapshot()
        }
        /// Classify finite two-column rows using the existing disk behavior.
        fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
            self.0.set(self.0.get() + 1);
            DiskProvider::new(1.0).classify(samples)
        }
        /// Return the existing exact disk measure and record this provider invocation.
        fn measure(
            &mut self,
            options: &MeasureOptions,
            policy: &GeometryWorkPolicy,
        ) -> RegionResult<MeasureEstimate> {
            self.0.set(self.0.get() + 1);
            DiskProvider::new(1.0).measure(options, policy)
        }
    }
    let callbacks = std::rc::Rc::new(Cell::new(0));
    let observed = DynamicRegion::new(Box::new(ObservedMeasure(callbacks.clone()))).unwrap();
    observed
        .measure(&MeasureOptions::default(), &GeometryWorkPolicy::default())
        .unwrap();
    assert!(callbacks.get() > 0);
    callbacks.set(0);
    for confidence_level in [
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -0.1,
        0.0,
        1.0,
        1.1,
    ] {
        let controls = MeasureOptions {
            confidence_level,
            ..Default::default()
        };
        assert!(matches!(
            observed.measure(&controls, &GeometryWorkPolicy::default()),
            Err(RegionError::InvalidInput(_))
        ));
        assert_eq!(callbacks.get(), 0);
    }
    let region = DynamicRegion::new(Box::new(DiskProvider::new(1.0))).unwrap();
    assert!(region.classify(array![[f64::NAN, 0.0]].view()).is_err());
    assert!(
        region
            .expanded(f64::NEG_INFINITY, &GeometryWorkPolicy::default())
            .is_err()
    );
    let options = RegionSamplingOptions {
        maximum_proposals: Some(1),
        ..RegionSamplingOptions::default()
    };
    match region.sample(2, &mut ChaCha8Rng::seed_from_u64(42), &options) {
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::WorkLimit,
            ..
        }) => (),
        Ok(partial) => {
            assert!(partial.attempted_count <= 1);
            assert_ne!(partial.termination, RegionSamplingTermination::Complete);
        }
        other => panic!("unexpected sampling work result: {other:?}"),
    }
    let invalid_policy = MeasureOptions {
        number_samples: Some(0),
        ..MeasureOptions::default()
    };
    assert!(
        region
            .measure(&invalid_policy, &GeometryWorkPolicy::default())
            .is_err()
    );
}
