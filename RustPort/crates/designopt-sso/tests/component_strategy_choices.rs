//! Small behavioral fixtures for independent trimming algorithms and lazy ranking choices.

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_regions::*;
use designopt_sso::component_strategies::*;
use designopt_sso::components::*;
use designopt_sso::{LeannessPolicy, TrimmingOrderMode, TrimmingPasses};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Return a positive-width scalar unit domain.
fn unit() -> DesignBox {
    DesignBox::new(array![0.0], array![1.0]).unwrap()
}

/// Own every array so request views stay valid for the whole synchronous callback.
struct Fixture {
    regions: Vec<Region>,
    layout: ComponentLayout,
    samples: Array2<f64>,
    acceptable: Array1<bool>,
    useful: Array1<bool>,
    scores: Array1<f64>,
    protected: Option<Array1<bool>>,
}

impl Fixture {
    /// Return borrowed, immutable prepared evidence with optional protected rows.
    fn input(&self) -> ComponentTrimmingInput<'_> {
        ComponentTrimmingInput {
            regions: &self.regions,
            layout: &self.layout,
            samples: self.samples.view(),
            acceptable: self.acceptable.view(),
            useful: self.useful.view(),
            scores: self.scores.view(),
            protected: self.protected.as_ref().map(|values| values.view()),
        }
    }
}

/// Use two scalar components. Either component can remove the same rejected product row.
fn two_components() -> Fixture {
    Fixture {
        regions: (0..2)
            .map(|_| Region::Planar(PlanarRegion::from_box(unit(), unit(), Vec::new()).unwrap()))
            .collect(),
        layout: ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap(),
        samples: array![[0.0, 0.0], [0.25, 0.25], [1.0, 0.75]],
        acceptable: array![true, true, false],
        useful: array![true, true, true],
        scores: array![-1.0, -1.0, 1.0],
        protected: None,
    }
}

/// Keep native proposal breadth, but run only the unanchored pass on one exclusion order.
fn settings() -> ComponentTrimmingOptions {
    ComponentTrimmingOptions {
        passes: TrimmingPasses::Single,
        order: TrimmingOrderMode::ScoreAscending,
        measure: MeasureOptions {
            number_samples: Some(32),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Run a request with an explicit deterministic native random generator.
fn execute(
    fixture: &Fixture,
    options: &ComponentTrimmingOptions,
    strategies: &mut ComponentTrimmingStrategies<'_>,
) -> Result<ComponentStrategyOutcome> {
    trim_components_with_strategies(
        fixture.input(),
        options,
        &mut ChaCha8Rng::seed_from_u64(3),
        None,
        strategies,
    )
}

/// Opposing cut, component, and pass preferences select different actual retained geometries.
#[test]
fn independent_rankings_change_real_geometry_and_keep_first_exact_ties() {
    let fixture = two_components();
    for sign in [-1.0, 1.0] {
        let mut rank = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
            Ok(vec![sign * diagnostic.component as f64])
        };
        let outcome = execute(
            &fixture,
            &settings(),
            &mut ComponentTrimmingStrategies {
                rankings: ComponentRankingStrategies {
                    component: Some(&mut rank),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let result = outcome.trimming.unwrap();
        let selected = usize::from(sign > 0.0);
        assert!(
            !result.candidate_regions[selected]
                .classify(array![[1.0]].view())
                .unwrap()
                .is_inside[0]
        );
        assert!(
            result.candidate_regions[1 - selected]
                .classify(array![[1.0]].view())
                .unwrap()
                .is_inside[0]
        );
        assert_eq!(result.residual_exclusions, 0);
    }
    let tied = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies::default(),
    )
    .unwrap()
    .trimming
    .unwrap();
    assert!(
        !tied.candidate_regions[0]
            .classify(array![[1.0]].view())
            .unwrap()
            .is_inside[0]
    );

    let cut_fixture = Fixture {
        regions: vec![Region::Planar(
            PlanarRegion::new(
                DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap(),
                Vec::new(),
            )
            .unwrap(),
        )],
        layout: ComponentLayout::new(vec![vec![0, 1]], 2).unwrap(),
        samples: array![[0.0, 0.5], [0.5, 0.0], [1.0, 1.0]],
        acceptable: array![true, true, false],
        useful: array![true, true, true],
        scores: array![-1.0, -1.0, 1.0],
        protected: None,
    };
    let probes = array![[0.75, 0.5], [0.5, 0.75], [1.0, 0.5], [0.5, 1.0]];
    let mut memberships = Vec::new();
    for sign in [-1.0, 1.0] {
        let mut rank = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
            let RegionCut::Planar(cut) = diagnostic.cut else {
                unreachable!()
            };
            Ok(vec![sign * cut.direction()[0]])
        };
        let result = execute(
            &cut_fixture,
            &settings(),
            &mut ComponentTrimmingStrategies {
                rankings: ComponentRankingStrategies {
                    cut: Some(&mut rank),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
        .trimming
        .unwrap();
        assert_eq!(result.retained_viable, 2);
        assert_eq!(
            result.residual_exclusions, 0,
            "cut status: {:?}",
            result.status
        );
        memberships.push(
            result.candidate_regions[0]
                .classify(probes.view())
                .unwrap()
                .is_inside,
        );
    }
    assert_ne!(memberships[0], memberships[1]);

    let pass_fixture = Fixture {
        regions: vec![Region::Planar(
            PlanarRegion::new(unit(), Vec::new()).unwrap(),
        )],
        layout: ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        samples: array![[0.0], [0.25], [0.75], [1.0]],
        acceptable: array![true, true, false, false],
        useful: array![true, true, true, true],
        scores: array![-1.0, -1.0, 1.0, 2.0],
        protected: None,
    };
    let mut retained = Vec::new();
    for sign in [-1.0, 1.0] {
        let mut rank =
            |diagnostic: &mut ComponentPassDiagnostic<'_>| Ok(vec![sign * diagnostic.pass as f64]);
        let result = execute(
            &pass_fixture,
            &ComponentTrimmingOptions {
                order: TrimmingOrderMode::ScoreAscendingThenDescending,
                ..settings()
            },
            &mut ComponentTrimmingStrategies {
                rankings: ComponentRankingStrategies {
                    pass: Some(&mut rank),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
        .trimming
        .unwrap();
        assert_eq!(result.passes_completed, 2);
        retained.push(
            result.candidate_regions[0]
                .classify(array![[0.5625]].view())
                .unwrap()
                .is_inside[0],
        );
    }
    assert_eq!(retained, vec![false, true]);
}

/// Invalid rank vectors fail before selection. A genuine callback error keeps its original variant and text.
#[test]
fn rankings_require_nonempty_finite_vectors_and_propagate_original_errors() {
    let fixture = two_components();
    for invalid in [
        vec![],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![f64::NEG_INFINITY],
    ] {
        for stage in 0..3 {
            let mut cut = |_: &mut ComponentCutDiagnostic<'_>| Ok(invalid.clone());
            let mut pass = |_: &mut ComponentPassDiagnostic<'_>| Ok(invalid.clone());
            let mut rankers = ComponentRankingStrategies::default();
            match stage {
                0 => rankers.cut = Some(&mut cut),
                1 => rankers.component = Some(&mut cut),
                _ => rankers.pass = Some(&mut pass),
            }
            let error = execute(
                &fixture,
                &settings(),
                &mut ComponentTrimmingStrategies {
                    rankings: rankers,
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert!(
                matches!(error,DesignOptError::InvalidInput(message) if message.contains("nonempty and finite"))
            );
        }
    }
    let expected = DesignOptError::Numerical("original rank callback".into());
    let mut rank = |_: &mut ComponentCutDiagnostic<'_>| {
        Err(ComponentStrategyError::Callback(expected.clone()))
    };
    let actual = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            rankings: ComponentRankingStrategies {
                cut: Some(&mut rank),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(actual, expected);
}

/// Cheap ranks never measure a trial. All repeated diagnostic measure reads share one concrete-trial calculation.
#[test]
fn lazy_measures_charge_once_per_trial_and_never_leak_across_geometry() {
    let fixture = two_components();
    let cheap = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies::default(),
    )
    .unwrap();
    assert_eq!(cheap.work.trial_measure_requests, 0);
    assert!(cheap.work.measure_requests > 0); // The selected output still has an actual measure.
    let reads = Rc::new(Cell::new(0));
    let mut rank = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
        reads.set(reads.get() + 1);
        let first = diagnostic.component_measure()?;
        assert_eq!(first, diagnostic.component_measure()?);
        let total = diagnostic.total_measure()?;
        assert!(total.is_finite());
        Ok(vec![first])
    };
    let measured = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            rankings: ComponentRankingStrategies {
                cut: Some(&mut rank),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(reads.get() > 0);
    assert_eq!(measured.work.trial_measure_requests, reads.get() * 2);
    assert_eq!(measured.work.trial_regions, reads.get());
    let first_reads = reads.get();
    let repeated = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            rankings: ComponentRankingStrategies {
                cut: Some(&mut rank),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        repeated.work.trial_measure_requests,
        (reads.get() - first_reads) * 2
    );
}

/// A consumed upper endpoint. Each payload clone owns its value.
#[derive(Clone)]
struct Upper(f64);
impl DynamicCutPayload for Upper {
    /// Detach the numerical description.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        Ok(Box::new(self.clone()))
    }
    /// Recover the fixture's description.
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Detached interval semantics with an observational event sink and deliberate unavailable operations.
#[derive(Clone)]
struct Interval {
    upper: f64,
    fail_trial: bool,
    fail_final: bool,
    events: Rc<RefCell<Vec<bool>>>,
}
impl DynamicRegionProvider for Interval {
    /// Copy every value that affects geometry. The shared event sink never affects a decision.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Export exact current interval bounds and operation capabilities.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        DynamicRegionSnapshot::new(
            RegionDescriptor::new(
                "strategy-interval",
                1,
                serde_json::json!({"upper":self.upper}),
            )?,
            unit(),
            DesignBox::new(array![0.0], array![self.upper])?,
            Some(DesignBox::new(array![0.0], array![self.upper])?),
            None,
            RegionCapabilities {
                trimming: true,
                containment: true,
                exact_measure: true,
                ..Default::default()
            },
        )
    }
    /// Classify the actual interval inclusively.
    fn classify(&mut self, rows: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        Ok(RegionClassification {
            is_inside: rows.column(0).mapv(|x| x >= 0.0 && x <= self.upper),
            score: rows.column(0).mapv(|x| x - self.upper),
        })
    }
    /// Return the exact physical interval length.
    fn exact_measure(&mut self, _: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(Some(self.upper))
    }
    /// Propose one midpoint between the largest viable row and the target.
    fn propose_trimming(
        &mut self,
        rows: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        let kept = (0..rows.nrows())
            .filter(|&i| keep[i])
            .map(|i| rows[[i, 0]])
            .fold(0.0_f64, f64::max);
        let upper = 0.5 * (kept + rows[[target, 0]]);
        Ok(vec![DynamicTrimmingProposal {
            removal: rows.column(0).mapv(|x| x > upper),
            metadata: serde_json::json!({"upper":upper}),
            payload: Box::new(Upper(upper)),
        }])
    }
    /// Execute distinct trial and final provider updates; unavailable calls preserve frozen input geometry.
    fn apply_trimmings(
        &mut self,
        _: ArrayView2<'_, f64>,
        _: ArrayView1<'_, bool>,
        cuts: &[Box<dyn DynamicCutPayload>],
        trial: bool,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        self.events.borrow_mut().push(trial);
        if (trial && self.fail_trial) || (!trial && self.fail_final) {
            return Err(RegionError::GeometryUnavailable {
                status: GeometryStatus::ArithmeticUnavailable,
                message: "fixture unavailable".into(),
            });
        }
        for cut in cuts {
            self.upper = self
                .upper
                .min(cut.as_any().downcast_ref::<Upper>().unwrap().0);
        }
        Ok(Box::new(self.clone()))
    }
    /// Prove whole-set interval containment from actual endpoints.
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
            method: "interval endpoint proof".into(),
            work: Some(DynamicWorkEvidence {
                callback_calls: Some(1),
                ..Default::default()
            }),
        })
    }
}

/// Missing trial or final geometry leaves the next real component eligible; trial data cannot become final geometry.
#[test]
fn unavailable_opaque_trials_and_finals_try_the_next_component() {
    for fail_trial in [true, false] {
        let mut fixture = two_components();
        let events = Rc::new(RefCell::new(Vec::new()));
        fixture.regions[0] = Region::Dynamic(
            DynamicRegion::new(Box::new(Interval {
                upper: 1.0,
                fail_trial,
                fail_final: !fail_trial,
                events: events.clone(),
            }))
            .unwrap(),
        );
        let outcome = execute(
            &fixture,
            &settings(),
            &mut ComponentTrimmingStrategies::default(),
        )
        .unwrap();
        let result = outcome.trimming.unwrap();
        assert_eq!(result.status, ComponentTrimStatus::GeometryUnavailable);
        assert_eq!(result.residual_exclusions, 0);
        assert!(
            result.candidate_regions[0]
                .classify(array![[1.0]].view())
                .unwrap()
                .is_inside[0]
        );
        assert!(
            !result.candidate_regions[1]
                .classify(array![[1.0]].view())
                .unwrap()
                .is_inside[0]
        );
        assert_eq!(
            *events.borrow(),
            if fail_trial {
                vec![true]
            } else {
                vec![true, false]
            }
        );
        assert!(outcome.work.provider_operations.iter().any(Option::is_none));
        assert_eq!(outcome.work.trial_regions, 1);
        assert_eq!(outcome.work.final_regions, if fail_trial { 1 } else { 2 });
    }
    let mut fixture = two_components();
    fixture.regions[0] = Region::Dynamic(
        DynamicRegion::new(Box::new(Interval {
            upper: 1.0,
            fail_trial: false,
            fail_final: false,
            events: Rc::new(RefCell::new(Vec::new())),
        }))
        .unwrap(),
    );
    let available = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies::default(),
    )
    .unwrap();
    assert_eq!(
        available.trimming.unwrap().status,
        ComponentTrimStatus::Complete
    );
    assert!(
        available
            .work
            .provider_operations
            .iter()
            .flatten()
            .any(|work| work.callback_calls == Some(1))
    );
}

/// Return caller geometry and optional external work; the coordinator must validate everything else.
struct Replacement {
    regions: Vec<Region>,
    work: ComponentExternalWork,
}
impl ComponentWholeTrimmer for Replacement {
    /// Preserve the request and return only geometry and explicitly supplied work facts.
    fn trim(
        &mut self,
        _: &ComponentTrimmerRequest<'_>,
        _: &mut ComponentTrimmingControls<'_, '_>,
        _: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        Ok(ComponentTrimmerOutput {
            candidate_regions: self.regions.clone(),
            work: self.work.clone(),
        })
    }
}

/// A whole trimmer can choose independent geometry, but cannot expand domains, sets, or protected evidence.
#[test]
fn whole_trimmer_geometry_is_revalidated_and_missing_work_stays_unknown() {
    let mut fixture = Fixture {
        regions: vec![Region::BoundingBox(BoundingBoxRegion::new(unit()).unwrap())],
        layout: ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        samples: array![[0.25], [0.75], [1.0]],
        acceptable: array![true, true, false],
        useful: array![true, true, true],
        scores: array![-1.0, -1.0, 1.0],
        protected: Some(array![true, false, false]),
    };
    let valid = Region::BoundingBox(
        BoundingBoxRegion::from_box(unit(), DesignBox::new(array![0.25], array![0.75]).unwrap())
            .unwrap(),
    );
    let mut trimmer = Replacement {
        regions: vec![valid.clone()],
        work: ComponentExternalWork::default(),
    };
    let outcome = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut trimmer),
            ..Default::default()
        },
    )
    .unwrap();
    let result = outcome.trimming.unwrap();
    assert_eq!(result.status, ComponentTrimStatus::CompletionUnavailable);
    assert_eq!(result.is_inside, array![true, true, false]);
    assert_eq!(result.retained_viable, 2);
    assert_eq!(result.residual_exclusions, 0);
    assert!(!result.search_complete);
    assert!(outcome.work.external.unwrap().passes_completed.is_none());
    assert_eq!(outcome.work.passes_completed, 0); // This is native observed work; opaque work remains None.
    trimmer.work.search_complete = Some(false);
    let incomplete = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut trimmer),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        incomplete.trimming.unwrap().status,
        ComponentTrimStatus::CompletionUnavailable
    );
    assert_eq!(
        incomplete.work.external.unwrap().search_complete,
        Some(false)
    );
    for invalid in [
        Region::BoundingBox(
            BoundingBoxRegion::new(DesignBox::new(array![0.0], array![2.0]).unwrap()).unwrap(),
        ),
        Region::BoundingBox(
            BoundingBoxRegion::from_box(unit(), DesignBox::new(array![0.5], array![0.75]).unwrap())
                .unwrap(),
        ),
    ] {
        let mut trimmer = Replacement {
            regions: vec![invalid],
            work: ComponentExternalWork::default(),
        };
        assert!(matches!(
            execute(
                &fixture,
                &settings(),
                &mut ComponentTrimmingStrategies {
                    trimmer: Some(&mut trimmer),
                    ..Default::default()
                }
            ),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    fixture.regions = vec![valid];
    let mut trimmer = Replacement {
        regions: vec![Region::BoundingBox(BoundingBoxRegion::new(unit()).unwrap())],
        work: ComponentExternalWork::default(),
    };
    assert!(
        matches!(execute(&fixture,&settings(),&mut ComponentTrimmingStrategies {trimmer:Some(&mut trimmer),..Default::default()}),Err(DesignOptError::InvalidInput(message)) if message.contains("expanded"))
    );
}

/// Delegate through shared native controls instead of reimplementing the search.
struct Delegate;
impl ComponentWholeTrimmer for Delegate {
    /// Forward the same rows, rankers, generator, and cumulative caps to the built-in algorithm.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        controls: &mut ComponentTrimmingControls<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        controls.run_builtin(request, rng)
    }
}

/// Hull attachment charges its appended vertices before classification, including at a near-limit row budget.
#[test]
fn hull_evidence_attachment_checks_supplied_rows_and_boundary_vertices_before_work() {
    let hull = ConvexHullRegion::from_box(unit(), unit(), &GeometryWorkPolicy::default()).unwrap();
    let vertices = hull.vertices().nrows();
    let fixture = Fixture {
        regions: vec![Region::ConvexHull(hull)],
        layout: ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        samples: array![[0.25], [0.75]],
        acceptable: array![true, true],
        useful: array![true, true],
        scores: array![-1.0, -1.0],
        protected: None,
    };
    let needed = 2 * fixture.samples.nrows() + vertices;
    let capped = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            limits: ComponentStrategyLimits {
                maximum_membership_evaluations: Some(needed - 1),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        capped.trimming.unwrap().status,
        ComponentTrimStatus::WorkLimit
    );
    assert_eq!(capped.work.membership_evaluations, fixture.samples.nrows());
    assert_eq!(capped.work.classification_calls, 1);
    let admitted = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            limits: ComponentStrategyLimits {
                maximum_membership_evaluations: Some(needed),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        admitted.trimming.unwrap().status,
        ComponentTrimStatus::Complete
    );
    assert_eq!(admitted.work.membership_evaluations, needed);
    assert_eq!(admitted.work.classification_calls, 2);
}

/// Whole-trimmer reports cannot waive mandatory validation caps. Original whole-callback errors propagate unchanged.
#[test]
fn whole_trimmer_caps_delegation_and_callback_failures_remain_truthful() {
    let fixture = two_components();
    let mut replacement = Replacement {
        regions: fixture.regions.clone(),
        work: ComponentExternalWork {
            search_complete: Some(true),
            ..Default::default()
        },
    };
    let output = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut replacement),
            limits: ComponentStrategyLimits {
                maximum_geometry_queries: Some(2),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(output.work.geometry_queries, 2);
    assert_eq!(
        output.trimming.unwrap().status,
        ComponentTrimStatus::WorkLimit
    );

    let row_budget = fixture.samples.nrows() * fixture.regions.len();
    let mut row_limited_delegate = Delegate;
    let delegated = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut row_limited_delegate),
            limits: ComponentStrategyLimits {
                maximum_membership_evaluations: Some(row_budget),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(delegated.work.membership_evaluations, row_budget);
    assert_eq!(
        delegated.trimming.unwrap().status,
        ComponentTrimStatus::WorkLimit
    );
    let output = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut replacement),
            limits: ComponentStrategyLimits {
                maximum_membership_evaluations: Some(0),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(output.trimming.is_none());
    assert_eq!(output.work.geometry_queries, 0);
    assert_eq!(output.work.membership_evaluations, 0);
    assert!(
        execute(
            &fixture,
            &ComponentTrimmingOptions {
                maximum_passes: Some(1),
                ..settings()
            },
            &mut ComponentTrimmingStrategies {
                trimmer: Some(&mut replacement),
                ..Default::default()
            }
        )
        .is_err()
    );

    let mut delegate = Delegate;
    let output = execute(
        &fixture,
        &ComponentTrimmingOptions {
            maximum_passes: Some(1),
            order: TrimmingOrderMode::ScoreAscendingThenDescending,
            ..settings()
        },
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut delegate),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(output.work.passes_completed, 1);
    assert_eq!(output.work.external.unwrap().passes_completed, Some(1));
    assert_eq!(
        output.trimming.unwrap().status,
        ComponentTrimStatus::WorkLimit
    );

    let expected = DesignOptError::Evaluation("original whole trimmer".into());
    let mut failure = |_: &ComponentTrimmerRequest<'_>,
                       _: &mut ComponentTrimmingControls<'_, '_>,
                       _: &mut dyn RngCore| Err(expected.clone());
    let actual = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut failure),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(actual, expected);
}

/// Catch a rejected delegated request, then return unchanged geometry for ordinary native postvalidation.
struct MalformedDelegate;
impl ComponentWholeTrimmer for MalformedDelegate {
    /// Submit an invalid row index. Pure input validation must reject it before geometry or row work.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        controls: &mut ComponentTrimmingControls<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        let orders = [vec![usize::MAX]];
        let delegated = ComponentTrimmerRequest {
            input: ComponentTrimmingInput {
                regions: request.input.regions,
                layout: request.input.layout,
                samples: request.input.samples.view(),
                acceptable: request.input.acceptable.view(),
                useful: request.input.useful.view(),
                scores: request.input.scores.view(),
                protected: request.input.protected.as_ref().map(|values| values.view()),
            },
            orders: &orders,
        };
        assert!(matches!(
            controls.run_builtin(&delegated, rng),
            Err(DesignOptError::InvalidInput(_))
        ));
        Ok(ComponentTrimmerOutput {
            candidate_regions: request.input.regions.to_vec(),
            work: ComponentExternalWork::default(),
        })
    }
}

/// Malformed delegation cannot panic or consume the budget reserved for authoritative output validation.
#[test]
fn delegated_orders_are_validated_before_queries_and_preserve_the_remaining_row_budget() {
    let fixture = two_components();
    let rows = fixture.samples.nrows() * fixture.regions.len();
    let mut trimmer = MalformedDelegate;
    let outcome = execute(
        &fixture,
        &settings(),
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut trimmer),
            limits: ComponentStrategyLimits {
                maximum_membership_evaluations: Some(3 * rows),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        outcome.trimming.unwrap().status,
        ComponentTrimStatus::CompletionUnavailable
    );
    assert_eq!(outcome.work.membership_evaluations, 3 * rows);
    assert_eq!(outcome.work.passes_completed, 0);
    assert_eq!(outcome.work.trial_regions, 0);
}

/// A workflow retains unknown external evidence without hidden model calls, even without stored iteration history.
#[test]
fn workflow_keeps_strategy_work_without_retained_history_or_extra_model_evaluations() {
    let domain = unit();
    let regions = vec![Region::BoundingBox(
        BoundingBoxRegion::new(domain.clone()).unwrap(),
    )];
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let mut replacement = Replacement {
        regions: regions.clone(),
        work: ComponentExternalWork::default(),
    };
    let mut sampler = |_: &[Region],
                       _: &ComponentLayout,
                       _: usize,
                       _: &mut dyn RngCore,
                       _: &RegionSamplingOptions| {
        Ok(RegionSamplingResult {
            samples: array![[0.25], [0.75]],
            padding_samples: Array2::zeros((0, 1)),
            requested: 2,
            attempted_count: 2,
            batches: 1,
            direction_draws: 0,
            termination: RegionSamplingTermination::Complete,
            history: None,
            elapsed_seconds: 0.0,
        })
    };
    let calls = Cell::new(0);
    let mut evaluator = |rows: ArrayView2<'_, f64>| {
        calls.set(calls.get() + rows.nrows());
        DesignEvaluation::new(rows.mapv(|x| x - 0.5), Array2::zeros((rows.nrows(), 0)))
    };
    let options = ComponentSsoOptions {
        number_samples: 2,
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(1),
        apply_leanness: LeannessPolicy::Never,
        shape_exploration: None,
        shape_consolidation: None,
        use_padding: false,
        retain_iterations: false,
        ..Default::default()
    };
    let result = optimize_components_with_callbacks(
        &mut evaluator,
        &regions,
        &domain,
        &layout,
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut ComponentSsoCallbacks {
            sampler: Some(&mut sampler),
            trimming: ComponentTrimmingStrategies {
                trimmer: Some(&mut replacement),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(result.evaluated_rows, 2);
    assert!(result.iterations.is_empty());
    assert_eq!(result.trimming_strategy_work.len(), 1);
    assert!(
        result.trimming_strategy_work[0]
            .external
            .as_ref()
            .unwrap()
            .passes_completed
            .is_none()
    );
    assert_ne!(
        result.termination_reason,
        ComponentTerminationReason::ConsolidationComplete
    );
}

/// Native proposal masks and final retained evidence must be admitted before cut application.
#[test]
fn native_planar_and_corner_refresh_cost_is_checked_before_cut_application() {
    for corner in [false, true] {
        for stored_definition in [false, true] {
            let samples = array![[0.0], [0.25], [1.0]];
            let mut region = if corner {
                Region::CornerRemoval(
                    CornerRemovalRegion::from_box(unit(), unit(), Vec::new()).unwrap(),
                )
            } else {
                Region::Planar(PlanarRegion::from_box(unit(), unit(), Vec::new()).unwrap())
            };
            if stored_definition {
                region = region.with_evidence(samples.view()).unwrap();
            }
            let fixture = Fixture {
                regions: vec![region],
                layout: ComponentLayout::new(vec![vec![0]], 1).unwrap(),
                samples,
                acceptable: array![true, true, false],
                useful: array![true, true, true],
                scores: array![-1.0, -1.0, 1.0],
                protected: None,
            };
            let initial_rows = fixture.samples.nrows();
            let options = settings();
            let native = &fixture.regions[0];
            let proposal_rows = native
                .proposal_classification_rows(
                    fixture.samples.view(),
                    2,
                    fixture.acceptable.view(),
                    &options.planar,
                    &options.corner,
                    &options.geometry_work,
                )
                .unwrap();
            let proposals = native
                .propose_trimming(
                    fixture.samples.view(),
                    2,
                    fixture.acceptable.view(),
                    &options.planar,
                    &options.corner,
                    &options.geometry_work,
                )
                .unwrap();
            let refresh_rows = native
                .trimming_classification_rows(
                    fixture.samples.view(),
                    fixture.acceptable.view(),
                    std::slice::from_ref(
                        &proposals
                            .iter()
                            .find(|proposal| {
                                proposal.removal[2] && (0..2).any(|row| !proposal.removal[row])
                            })
                            .expect("fixture has a target-removing viable cut")
                            .cut,
                    ),
                    false,
                    &options.geometry_work,
                )
                .unwrap();
            let cap = initial_rows + proposal_rows + refresh_rows - 1;
            let outcome = execute(
                &fixture,
                &settings(),
                &mut ComponentTrimmingStrategies {
                    limits: ComponentStrategyLimits {
                        maximum_membership_evaluations: Some(cap),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                outcome.trimming.unwrap().status,
                ComponentTrimStatus::WorkLimit
            );
            assert_eq!(
                outcome.work.final_regions, 0,
                "native construction exceeded its refresh-row admission: corner={corner}, stored_definition={stored_definition}, cap={cap}"
            );
            assert_eq!(outcome.work.trial_regions, 0);
            assert!(outcome.work.membership_evaluations <= cap);
            assert!(outcome.work.membership_admissions.iter().all(|entry| {
                !matches!(
                    entry.operation,
                    ComponentMembershipOperation::CutApplication
                )
            }));

            // With exactly enough rows, application completes. The following explicit validation cannot enter.
            let admitted = execute(
                &fixture,
                &settings(),
                &mut ComponentTrimmingStrategies {
                    limits: ComponentStrategyLimits {
                        maximum_membership_evaluations: Some(
                            initial_rows + proposal_rows + refresh_rows,
                        ),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                admitted.work.final_regions, 1,
                "corner={corner}, stored_definition={stored_definition}: {:?}",
                admitted.work
            );
            let application = admitted
                .work
                .membership_admissions
                .iter()
                .find(|entry| {
                    matches!(
                        entry.operation,
                        ComponentMembershipOperation::CutApplication
                    )
                })
                .unwrap();
            assert_eq!(application.rows_admitted, refresh_rows);
            assert_eq!(application.completed_rows, Some(refresh_rows));
            assert_eq!(
                application.completed_classification_calls,
                Some(usize::from(refresh_rows > 0))
            );
            assert_eq!(
                admitted.work.membership_evaluations,
                initial_rows + proposal_rows + refresh_rows
            );
            assert_eq!(admitted.work.membership_rows_reserved, 0);
        }
    }
}

/// Geometry context distinguishes equal populations and equal analytic product measures without lazy measure reads.
#[test]
fn pass_rankers_inspect_candidate_geometry_and_cuts_without_eager_measures() {
    let mut fixture = two_components();
    fixture.samples[[2, 1]] = 1.0;
    let mut selected = Vec::new();
    for sign in [-1.0, 1.0] {
        let phase = Cell::new(0usize);
        let mut component_rank = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
            Ok(vec![f64::from(diagnostic.component == phase.get())])
        };
        let mut observations = Vec::new();
        let mut pass_rank = |diagnostic: &mut ComponentPassDiagnostic<'_>| {
            assert_eq!(diagnostic.cuts.len(), 1);
            let changed = diagnostic.cuts[0].component;
            assert!(matches!(diagnostic.cuts[0].cut, RegionCut::Planar(_)));
            let mut analytic_product = 1.0;
            for region in diagnostic.regions {
                let Region::Planar(planar) = region else {
                    unreachable!()
                };
                if let Some(cut) = planar.cuts().first() {
                    // These scalar cuts retain [0,anchor]. No geometry measure operation is needed.
                    analytic_product *= cut.anchor()[0];
                }
            }
            observations.push((
                diagnostic.viable_inside,
                diagnostic.excluded_inside,
                analytic_product,
            ));
            phase.set(phase.get() + 1);
            Ok(vec![sign * changed as f64])
        };
        let outcome = execute(
            &fixture,
            &ComponentTrimmingOptions {
                order: TrimmingOrderMode::ScoreAscendingThenDescending,
                ..settings()
            },
            &mut ComponentTrimmingStrategies {
                rankings: ComponentRankingStrategies {
                    component: Some(&mut component_rank),
                    pass: Some(&mut pass_rank),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(observations.len(), 2);
        assert_eq!(observations[0], observations[1]);
        assert_eq!(outcome.work.trial_measure_requests, 0);
        let result = outcome.trimming.unwrap();
        assert!(result.diagnostics.is_none());
        selected.push(
            result
                .candidate_regions
                .iter()
                .position(|region| {
                    let Region::Planar(planar) = region else {
                        unreachable!()
                    };
                    !planar.cuts().is_empty()
                })
                .unwrap(),
        );
    }
    assert_eq!(selected, vec![0, 1]);
}

/// A measure can fail before classification. Admission is retained without fabricated completed work.
#[test]
fn failed_native_measure_preserves_reserved_rows_and_unknown_completion() {
    let region = Region::CornerRemoval(
        CornerRemovalRegion::new(
            unit(),
            vec![CornerCut::new(array![0.75], array![true]).unwrap()],
        )
        .unwrap(),
    );
    let fixture = Fixture {
        regions: vec![region],
        layout: ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        samples: array![[0.0], [0.25]],
        acceptable: array![true, true],
        useful: array![true, true],
        scores: array![-1.0, -1.0],
        protected: None,
    };
    let outcome = execute(
        &fixture,
        &ComponentTrimmingOptions {
            geometry_work: GeometryWorkPolicy {
                maximum_cells: Some(0),
                ..Default::default()
            },
            ..settings()
        },
        &mut ComponentTrimmingStrategies::default(),
    )
    .unwrap();
    assert_eq!(
        outcome.trimming.unwrap().status,
        ComponentTrimStatus::WorkLimit
    );
    let measure = outcome.work.membership_admissions.last().unwrap();
    assert!(matches!(
        measure.operation,
        ComponentMembershipOperation::Measure
    ));
    assert_eq!(measure.rows_admitted, 32);
    assert_eq!(measure.completed_rows, None);
    assert_eq!(measure.completed_classification_calls, None);
    assert_eq!(outcome.work.membership_rows_reserved, 32);
    // Pending initialization, initial labels, and output attachment each returned two rows.
    // The failed exact measure added no observed rows or classification calls.
    assert_eq!(outcome.work.membership_evaluations, 6);
    assert_eq!(outcome.work.classification_calls, 3);
}

/// Immutable control reads cannot widen original caps. Returning an earlier complete result cannot hide later limits.
#[test]
fn original_caps_survive_local_configuration_changes_and_repeated_delegation() {
    let fixture = Fixture {
        regions: vec![Region::CornerRemoval(
            CornerRemovalRegion::new(unit(), Vec::new()).unwrap(),
        )],
        layout: ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        // Two rows retain the original cap of 15 while admitting pending initialization,
        // both corner directions, final refreshed evidence, and selected-cut validation.
        samples: array![[0.0], [1.0]],
        acceptable: array![true, false],
        useful: array![true, true],
        scores: array![-1.0, 1.0],
        protected: None,
    };
    for cap in 0..4 {
        let options = ComponentTrimmingOptions {
            maximum_passes: (cap == 0).then_some(1),
            maximum_candidates: (cap == 1).then_some(1),
            measure: MeasureOptions {
                maximum_evaluations: Some(64),
                ..settings().measure
            },
            geometry_work: GeometryWorkPolicy {
                maximum_cells: Some(1000),
                ..Default::default()
            },
            ..settings()
        };
        let limits = ComponentStrategyLimits {
            maximum_geometry_queries: (cap == 2).then_some(8),
            maximum_membership_evaluations: (cap == 3).then_some(15),
        };
        let mut delegate = |request: &ComponentTrimmerRequest<'_>,
                            controls: &mut ComponentTrimmingControls<'_, '_>,
                            rng: &mut dyn RngCore| {
            assert_eq!(controls.options().maximum_passes, options.maximum_passes);
            assert_eq!(
                controls.options().maximum_candidates,
                options.maximum_candidates
            );
            assert_eq!(
                controls.limits().maximum_geometry_queries,
                limits.maximum_geometry_queries
            );
            assert_eq!(
                controls.limits().maximum_membership_evaluations,
                limits.maximum_membership_evaluations
            );
            let first = controls.run_builtin(request, rng)?;
            assert_eq!(
                first.work.search_complete,
                Some(true),
                "cap={cap}: {:?}",
                first.work
            );
            let mut local_options = controls.options().clone();
            local_options.maximum_passes = None;
            local_options.maximum_candidates = None;
            local_options.measure.maximum_evaluations = None;
            local_options.geometry_work.maximum_cells = None;
            let mut local_limits = controls.limits().clone();
            local_limits.maximum_geometry_queries = None;
            local_limits.maximum_membership_evaluations = None;
            assert!(local_options.maximum_passes.is_none());
            assert!(local_limits.maximum_geometry_queries.is_none());
            assert_eq!(controls.options().maximum_passes, options.maximum_passes);
            assert_eq!(
                controls.options().maximum_candidates,
                options.maximum_candidates
            );
            assert_eq!(controls.options().measure.maximum_evaluations, Some(64));
            assert_eq!(controls.options().geometry_work.maximum_cells, Some(1000));
            assert_eq!(
                controls.limits().maximum_geometry_queries,
                limits.maximum_geometry_queries
            );
            assert_eq!(
                controls.limits().maximum_membership_evaluations,
                limits.maximum_membership_evaluations
            );
            let second = controls.run_builtin(request, rng)?;
            assert_eq!(second.work.search_complete, Some(false));
            Ok(first)
        };
        let outcome = execute(
            &fixture,
            &options,
            &mut ComponentTrimmingStrategies {
                trimmer: Some(&mut delegate),
                limits: limits.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            outcome.work.external.as_ref().unwrap().search_complete,
            Some(true)
        );
        assert_eq!(
            outcome.trimming.as_ref().unwrap().status,
            ComponentTrimStatus::WorkLimit
        );
        assert!(!outcome.trimming.unwrap().search_complete);
        match cap {
            0 => assert_eq!(outcome.work.passes_completed, 1),
            1 => assert_eq!(outcome.work.trial_regions + outcome.work.final_regions, 1),
            2 => assert_eq!(outcome.work.geometry_queries, 8),
            3 => assert!(
                outcome.work.membership_evaluations + outcome.work.membership_rows_reserved <= 15
            ),
            _ => unreachable!(),
        }
    }
}
