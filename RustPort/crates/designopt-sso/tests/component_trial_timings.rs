//! Check component trimming timings and complete evidence from selected box cuts.

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, Region, RegionSamplingOptions, RegionSamplingResult,
    RegionSamplingTermination,
};
use designopt_sso::component_strategies::*;
use designopt_sso::components::*;
use designopt_sso::{LeannessPolicy, RequirementSpace, TrimmingOrderMode, TrimmingPasses};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return a scalar unit box with prior inside evidence, including an unsupplied midpoint.
fn prior_box() -> (DesignBox, ComponentLayout, Vec<Region>) {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let region = BoundingBoxRegion::from_box(domain.clone(), domain.clone())
        .unwrap()
        .with_evidence(array![[0.0], [0.5], [1.0]].view())
        .unwrap();
    (
        domain,
        ComponentLayout::new(vec![vec![0]], 1).unwrap(),
        vec![Region::BoundingBox(region)],
    )
}

/// Check available stage seconds without requiring a minimum duration or a machine speed.
fn assert_available_seconds(timings: Option<&designopt_sso::TrimmingTimings>) {
    let timings = timings.expect("native component trimming must report internal durations");
    for seconds in [timings.propose, timings.rank, timings.apply] {
        assert!(seconds.is_finite() && seconds >= 0.0);
    }
}

/// Both native paths publish complete box evidence under an actual one-construction budget.
#[test]
fn selected_box_cuts_preserve_prior_evidence_without_trial_constructions() {
    let (_, layout, regions) = prior_box();
    let samples = array![[0.2], [0.8], [1.0]];
    let acceptable = array![true, true, false];
    let useful = Array1::from_elem(3, true);
    let scores = array![-1.0, -1.0, 1.0];
    let options = ComponentTrimmingOptions {
        passes: TrimmingPasses::Single,
        order: TrimmingOrderMode::ScoreAscending,
        maximum_candidates: Some(1),
        retain_diagnostics: false,
        ..Default::default()
    };
    let ordinary = trim_components(
        &regions,
        &layout,
        samples.view(),
        acceptable.view(),
        useful.view(),
        scores.view(),
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    let strategy = trim_components_with_strategies(
        ComponentTrimmingInput {
            regions: &regions,
            layout: &layout,
            samples: samples.view(),
            acceptable: acceptable.view(),
            useful: useful.view(),
            scores: scores.view(),
            protected: None,
        },
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        None,
        &mut ComponentTrimmingStrategies::default(),
    )
    .unwrap();
    assert_eq!(strategy.work.trial_regions, 0);
    assert_eq!(strategy.work.final_regions, 1);
    assert_eq!(strategy.work.trial_measure_requests, 0);
    for result in [ordinary, strategy.trimming.unwrap()] {
        assert_available_seconds(result.timings.as_ref());
        assert!(result.diagnostics.is_none());
        assert_eq!(result.applied_box_components, vec![0]);
        assert!(result.search_complete);
        assert_eq!(result.candidates_evaluated, 1);
        assert!(result.trial_membership_requests > 0);
        assert_eq!(
            result.trial_membership_rows,
            3 * result.trial_membership_requests
        );
        assert_eq!(result.trial_membership_classification_calls, 0);
        assert_eq!(result.is_inside, acceptable);
        let region = &result.candidate_regions[0];
        assert_eq!(
            region.classify(samples.view()).unwrap().is_inside,
            result.is_inside
        );
        let definition = region.definition().unwrap();
        for (point, inside) in [(0.5, true), (1.0, false)] {
            assert!(
                definition
                    .samples()
                    .column(0)
                    .iter()
                    .enumerate()
                    .any(|(row, x)| { *x == point && definition.is_inside()[row] == inside })
            );
        }
    }
}

/// Return source geometry without claiming unobserved internal work or durations.
struct KeepGeometry;

impl ComponentWholeTrimmer for KeepGeometry {
    /// Return unchanged regions and unavailable external counts from the immutable request.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        _: &mut ComponentTrimmingControls<'_, '_>,
        _: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        Ok(ComponentTrimmerOutput {
            candidate_regions: request.input.regions.to_vec(),
            work: ComponentExternalWork::default(),
        })
    }
}

/// Opaque whole-trimmer validation cannot invent internal stage durations.
#[test]
fn whole_trimmer_internal_durations_remain_unavailable() {
    let (_, layout, regions) = prior_box();
    let samples = array![[0.2], [0.8], [1.0]];
    let acceptable = array![true, true, false];
    let useful = Array1::from_elem(3, true);
    let scores = array![-1.0, -1.0, 1.0];
    let result = trim_components_with_strategies(
        ComponentTrimmingInput {
            regions: &regions,
            layout: &layout,
            samples: samples.view(),
            acceptable: acceptable.view(),
            useful: useful.view(),
            scores: scores.view(),
            protected: None,
        },
        &ComponentTrimmingOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
        None,
        &mut ComponentTrimmingStrategies {
            trimmer: Some(&mut KeepGeometry),
            ..Default::default()
        },
    )
    .unwrap()
    .trimming
    .unwrap();
    assert!(result.timings.is_none());
    assert!(result.applied_box_components.is_empty());
    // Unchanged bounds cannot certify a completed native update. Opaque output still attaches supplied rows.
    assert_eq!(
        result.candidate_regions[0].definition().unwrap().samples(),
        &samples
    );
    assert_eq!(result.status, ComponentTrimStatus::CompletionUnavailable);
    assert_eq!(result.trial_membership_requests, 0);
    assert_eq!(result.trial_membership_rows, 0);
    assert_eq!(result.trial_membership_classification_calls, 0);
}

/// Progress receives native times without histories. Rollback, no-trim, and opaque times remain unavailable.
#[test]
fn progress_retains_timing_availability_without_iteration_or_trim_history() {
    for (strategy, custom) in [(false, false), (true, false), (false, true)] {
        for (all_acceptable, all_rejected) in [(false, false), (true, false), (false, true)] {
            let (domain, layout, regions) = prior_box();
            let options = ComponentSsoOptions {
                number_samples: 3,
                maximum_exploration_iterations: Some(0),
                maximum_consolidation_iterations: Some(1),
                apply_leanness: LeannessPolicy::Never,
                shape_exploration: None,
                shape_consolidation: None,
                use_padding: false,
                retain_iterations: false,
                retain_trimming: false,
                requirement_space: RequirementSpace::Omega0,
                ..Default::default()
            };
            let mut sampler = |_: &[Region],
                               _: &ComponentLayout,
                               _: usize,
                               _: &mut dyn RngCore,
                               _: &RegionSamplingOptions| {
                Ok(RegionSamplingResult {
                    requested: 3,
                    samples: array![[0.2], [0.8], [1.0]],
                    padding_samples: Array2::zeros((0, 1)),
                    attempted_count: 3,
                    batches: 1,
                    direction_draws: 0,
                    termination: RegionSamplingTermination::Complete,
                    history: None,
                    elapsed_seconds: 0.0,
                })
            };
            let mut model = |samples: ArrayView2<'_, f64>| {
                DesignEvaluation::new(
                    Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
                        if all_rejected {
                            1.0
                        } else if all_acceptable {
                            -1.0
                        } else {
                            samples[[row, 0]] - 0.9
                        }
                    }),
                    Array2::zeros((samples.nrows(), 0)),
                )
            };
            let mut observed = 0;
            let mut progress = |record: &ComponentIterationRecord| {
                observed += 1;
                assert!(record.trimming.is_none());
                assert_eq!(record.rolled_back, all_rejected);
                if all_acceptable || all_rejected || custom {
                    assert!(record.trimming_timings.is_none());
                } else {
                    assert_available_seconds(record.trimming_timings.as_ref());
                }
                false
            };
            let mut rank = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
                Ok(vec![diagnostic.viable_inside as f64])
            };
            let mut keep_geometry = KeepGeometry;
            let mut callbacks = ComponentSsoCallbacks {
                progress: Some(&mut progress),
                sampler: Some(&mut sampler),
                ..Default::default()
            };
            if strategy {
                callbacks.trimming.rankings.cut = Some(&mut rank);
            } else if custom {
                callbacks.trimming.trimmer = Some(&mut keep_geometry);
            }
            let result = optimize_components_with_callbacks(
                &mut model,
                &regions,
                &domain,
                &layout,
                &options,
                &mut ChaCha8Rng::seed_from_u64(1),
                &mut callbacks,
            )
            .unwrap();
            assert!(result.iterations.is_empty());
            assert_eq!(observed, 1);
            if !all_acceptable && !all_rejected && !custom {
                let definition = result.candidate_regions[0].definition().unwrap();
                assert!(
                    definition
                        .samples()
                        .column(0)
                        .iter()
                        .enumerate()
                        .any(|(row, x)| { *x == 0.5 && definition.is_inside()[row] })
                );
            }
        }
    }
}
