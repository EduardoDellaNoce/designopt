//! Dynamic component initialization, mutable updates, proof evidence, and evaluator preflight.

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_regions::*;
use designopt_sso::LeannessPolicy;
use designopt_sso::components::*;
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::any::Any;
use std::cell::Cell;
use std::sync::{Arc, Mutex};

/// Return the fixed local unit domain.
fn domain() -> DesignBox {
    DesignBox::new(array![0.0], array![1.0]).unwrap()
}

/// A consumed opaque cut. Every detached clone owns its numerical cell.
/// The mutex lets an application consume the description through a shared reference.
struct UpperCut(Mutex<Option<f64>>);
impl DynamicCutPayload for UpperCut {
    /// Return an independent payload whose consumption cannot affect a retained description.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        Ok(Box::new(UpperCut(Mutex::new(*self.0.lock().unwrap()))))
    }
    /// Recover this fixture's typed native description.
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A closed scalar interval with detached mutable geometry and a purely observational event sink.
#[derive(Clone)]
struct IntervalProvider {
    upper: f64,
    fail_final: bool,
    events: Arc<Mutex<Vec<&'static str>>>,
}
impl DynamicRegionProvider for IntervalProvider {
    /// Copy all numerical state. Sharing the event sink cannot change geometry or decisions.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Export the actual interval state and explicit capabilities.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        let support = DesignBox::new(array![0.0], array![self.upper])?;
        DynamicRegionSnapshot::new(
            RegionDescriptor::new(
                "component.fixture.interval",
                1,
                serde_json::json!({"upper":self.upper,"fail_final":self.fail_final}),
            )?,
            domain(),
            support.clone(),
            Some(support),
            None,
            RegionCapabilities {
                rejection_sampling: true,
                exact_measure: true,
                initialize: true,
                growth: true,
                trimming: true,
                geometry_change: true,
                containment: true,
                ..Default::default()
            },
        )
    }
    /// Classify by the actual retained closed interval rather than by sample evidence.
    fn classify(&mut self, rows: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let score = rows.column(0).mapv(|x| (-x).max(x - self.upper));
        Ok(RegionClassification {
            is_inside: score.mapv(|value| value <= 0.0),
            score,
        })
    }
    /// Return exact one-dimensional interval measure.
    fn exact_measure(&mut self, _: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(Some(self.upper))
    }
    /// Mutate only the detached working interval during initialization.
    fn initialize_from_box(
        &mut self,
        seed: &DesignBox,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        if seed.lower()[0] != 0.0 {
            return Err(RegionError::InvalidInput(
                "fixture seed starts at zero".into(),
            ));
        }
        self.events.lock().unwrap().push("initialize");
        self.upper = seed.upper()[0];
        Ok(Box::new(self.clone()))
    }
    /// Grow the actual interval by a domain-relative rate on detached state.
    fn expanded(
        &mut self,
        rate: f64,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.events.lock().unwrap().push("grow");
        self.upper = (self.upper + rate).min(1.0);
        Ok(Box::new(self.clone()))
    }
    /// Propose a midpoint support cut when the rejected row lies above all preferred keep rows.
    fn propose_trimming(
        &mut self,
        rows: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        let retained = (0..rows.nrows())
            .filter(|&i| keep[i])
            .map(|i| rows[[i, 0]])
            .fold(0.0_f64, f64::max);
        if rows[[target, 0]] <= retained {
            return Ok(Vec::new());
        }
        let upper = 0.5 * (rows[[target, 0]] + retained);
        Ok(vec![DynamicTrimmingProposal {
            removal: rows.column(0).mapv(|x| x > upper),
            metadata: serde_json::json!({"upper":upper}),
            payload: Box::new(UpperCut(Mutex::new(Some(upper)))),
        }])
    }
    /// Consume detached payloads and return independent actual trial or final geometry.
    fn apply_trimmings(
        &mut self,
        _: ArrayView2<'_, f64>,
        _: ArrayView1<'_, bool>,
        cuts: &[Box<dyn DynamicCutPayload>],
        trial: bool,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.events
            .lock()
            .unwrap()
            .push(if trial { "trial" } else { "final" });
        if !trial && self.fail_final {
            return Err(RegionError::GeometryUnavailable {
                status: GeometryStatus::ArithmeticUnavailable,
                message: "fixture final geometry unavailable".into(),
            });
        }
        for cut in cuts {
            let payload = cut.as_any().downcast_ref::<UpperCut>().unwrap();
            let upper =
                payload
                    .0
                    .lock()
                    .unwrap()
                    .take()
                    .ok_or_else(|| RegionError::CallbackFailure {
                        operation: "cut consumption".into(),
                        message: "shared payload was consumed".into(),
                    })?;
            self.upper = self.upper.min(upper);
        }
        Ok(Box::new(self.clone()))
    }
    /// Compare matching closed intervals by normalized upper-endpoint displacement.
    fn geometry_change(
        &mut self,
        other: &Region,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        let other = other
            .as_dynamic()
            .unwrap()
            .provider_as_any()
            .downcast_ref::<Self>()
            .unwrap();
        Ok(DynamicGeometryEvidence {
            change: Some((self.upper - other.upper).abs()),
            complete: true,
            status: None,
            metric: "unit-domain interval upper endpoint".into(),
            numerical_tolerance: None,
            work: Some(DynamicWorkEvidence {
                callback_calls: Some(1),
                ..Default::default()
            }),
        })
    }
    /// Prove whole-set containment by closed interval endpoints, without sampled agreement.
    fn geometry_subset_evidence(
        &mut self,
        other: &Region,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        let other = other
            .as_dynamic()
            .unwrap()
            .provider_as_any()
            .downcast_ref::<Self>()
            .unwrap();
        Ok(DynamicSubsetEvidence {
            is_subset: Some(self.upper <= other.upper),
            complete: true,
            status: None,
            method: "closed interval endpoint containment".into(),
            work: None,
        })
    }
}

/// Configure one exploration iteration with evaluated rows only.
fn options() -> ComponentSsoOptions {
    ComponentSsoOptions {
        number_samples: 2,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        adaptive_growth: false,
        growth_rate: 0.1,
        apply_leanness: LeannessPolicy::Never,
        use_padding: false,
        shape_exploration: None,
        shape_consolidation: None,
        retain_regions: true,
        ..Default::default()
    }
}

/// Return the exact requested finite deterministic product sample with explicit proposal work.
fn sampler(
    _: &[Region],
    _: &ComponentLayout,
    count: usize,
    _: &mut dyn RngCore,
    _: &RegionSamplingOptions,
) -> Result<RegionSamplingResult> {
    Ok(RegionSamplingResult {
        samples: Array2::from_shape_fn((count, 1), |(i, _)| if i == 0 { 0.2 } else { 0.8 }),
        padding_samples: Array2::zeros((0, 1)),
        requested: count,
        attempted_count: count,
        batches: 1,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: None,
        elapsed_seconds: 0.0,
    })
}

/// Return the coupled model requirement x<=0.5 without physical requirements.
fn model(rows: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(rows.mapv(|x| x - 0.5), Array2::zeros((rows.nrows(), 0)))
}

/// Make an independent dynamic region with an actual interval rule and an observational event sink.
fn initial(fail_final: bool, events: Arc<Mutex<Vec<&'static str>>>) -> Vec<Region> {
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let mut factory = |_: &DesignBox| {
        Ok(Region::Dynamic(DynamicRegion::new(Box::new(
            IntervalProvider {
                upper: 1.0,
                fail_final,
                events: events.clone(),
            },
        ))?))
    };
    initialize_component_regions_with_factories(
        &DesignBox::new(array![0.0], array![0.8]).unwrap(),
        &domain(),
        &layout,
        &mut [&mut factory],
        &GeometryWorkPolicy::default(),
    )
    .unwrap()
}

/// Mutable initialization, growth, trial ranking, and selected final updates preserve every retained snapshot.
#[test]
fn dynamic_workflow_uses_own_geometry_and_detached_final_updates() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let initial = initial(false, events.clone());
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let mut draw = sampler;
    let mut callbacks = ComponentSsoCallbacks {
        sampler: Some(&mut draw),
        ..Default::default()
    };
    let result = optimize_components_with_callbacks(
        &mut model,
        &initial,
        &domain(),
        &layout,
        &options(),
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(initial[0].sampling_box().upper()[0], 0.8);
    assert_eq!(result.final_measure, Some(0.5));
    assert_eq!(
        result.iterations[0].regions_before.as_ref().unwrap()[0]
            .sampling_box()
            .upper()[0],
        0.9
    );
    assert_eq!(
        result.candidate_regions[0]
            .classify(array![[0.2], [0.8]].view())
            .unwrap()
            .is_inside,
        array![true, false]
    );
    for event in ["initialize", "grow", "trial", "final"] {
        assert!(events.lock().unwrap().contains(&event));
    }
}

/// Missing analytical update capabilities fail before the first evaluator call.
#[test]
fn query_only_analytical_regions_fail_component_preflight_without_model_work() {
    let initial = vec![Region::Dynamic(
        analytical_region(
            RegionDescriptor::new("query-only", 1, serde_json::json!({})).unwrap(),
            domain(),
            None,
            true,
            None,
        )
        .unwrap(),
    )];
    let evaluated = Cell::new(0);
    let mut evaluator = |rows: ArrayView2<'_, f64>| {
        evaluated.set(evaluated.get() + rows.nrows());
        model(rows)
    };
    let error = optimize_components(
        &mut evaluator,
        &initial,
        &domain(),
        &ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        &options(),
        &mut ChaCha8Rng::seed_from_u64(2),
    )
    .unwrap_err();
    assert!(matches!(error, DesignOptError::InvalidInput(_)));
    assert_eq!(evaluated.get(), 0);
}

/// An unavailable selected update drops only that cut, and the run status reports the incomplete search.
#[test]
fn unavailable_final_dynamic_update_drops_only_its_cut() {
    let initial = initial(true, Arc::new(Mutex::new(Vec::new())));
    let mut draw = sampler;
    let mut callbacks = ComponentSsoCallbacks {
        sampler: Some(&mut draw),
        ..Default::default()
    };
    let result = optimize_components_with_callbacks(
        &mut model,
        &initial,
        &domain(),
        &ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        &options(),
        &mut ChaCha8Rng::seed_from_u64(3),
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::GeometryUnavailable
    );
    assert_eq!(
        result.geometry_status,
        Some(GeometryStatus::ArithmeticUnavailable)
    );
    assert_eq!(result.evaluated_rows, 2);
    assert_eq!(result.candidate_regions[0].sampling_box().upper()[0], 0.9);
}

/// Provider metric identifiers and unknown work counters remain explicit even when iteration history is disabled.
#[test]
fn dynamic_geometry_work_survives_disabled_iteration_history() {
    let initial = initial(false, Arc::new(Mutex::new(Vec::new())));
    let mut controls = options();
    controls.fixed_exploration_iterations = false;
    controls.exploration_geometry_tolerance = 0.11;
    controls.maximum_exploration_iterations = Some(2);
    controls.retain_iterations = false;
    let mut all_good = |rows: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((rows.nrows(), 1), -1.0),
            Array2::zeros((rows.nrows(), 0)),
        )
    };
    let result = optimize_components(
        &mut all_good,
        &initial,
        &domain(),
        &ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        &controls,
        &mut ChaCha8Rng::seed_from_u64(4),
    )
    .unwrap();
    assert_eq!(result.n_iterations, 1);
    assert!(result.iterations.is_empty());
    assert_eq!(result.geometry_linear_programs, 0);
    assert_eq!(result.provider_geometry_work.len(), 1);
    let work = result.provider_geometry_work[0].as_ref().unwrap();
    assert_eq!(work.callback_calls, Some(1));
    assert_eq!(work.geometry_cells, None);
}
