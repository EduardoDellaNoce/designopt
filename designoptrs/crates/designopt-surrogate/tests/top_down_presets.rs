//! Behavior checks for the top-down model-type presets: names, matched pairs, and one scheduled round.

use designopt_core::{DesignBox, DistanceMetric, Result};
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// The two preset names round trip under the choice-name rule, so letter-case and `_` variants name a preset, and
/// short forms are rejected.
///
/// Regression: an alias is accepted, or a name is spelled differently from the DesignOptPy `model_type` value,
/// so the same preset name behaves differently across interfaces.
#[test]
fn top_down_model_type_names_follow_the_choice_name_rule() {
    for (model_type, name) in [
        (TopDownModelType::Gaussian, "gaussian"),
        (TopDownModelType::PointPrediction, "point-prediction"),
    ] {
        assert_eq!(model_type.as_str(), name);
        assert_eq!(TopDownModelType::from_name(name), Some(model_type));
    }
    assert_eq!(
        TopDownModelType::from_name("Point_Prediction"),
        Some(TopDownModelType::PointPrediction)
    );
    for alias in ["point", "pointprediction", "point prediction"] {
        assert_eq!(TopDownModelType::from_name(alias), None, "{alias}");
    }
    assert_eq!(TopDownModelType::default(), TopDownModelType::Gaussian);
}

/// Each preset returns the model of its family with the selector of the same family and default settings.
///
/// Regression: a preset selects the model or the sampler of the other family, or changes the default
/// trial count, exploration factor, or pool settings.
#[test]
fn top_down_presets_pair_each_model_with_its_selectors() {
    let model = TopDownModelType::Gaussian.default_model();
    assert!(matches!(model, TopDownModel::Gaussian(_)));
    assert_eq!(model.model_type(), TopDownModelType::Gaussian);
    match TopDownModelType::Gaussian.default_selector() {
        TopDownSelector::Optimal(options) => {
            assert_eq!(options.trial_count, 10);
            assert_eq!(options.exploration_factor, None);
        }
        other => panic!("optimal selector expected, got {other:?}"),
    }

    let model = TopDownModelType::PointPrediction.default_model();
    assert!(matches!(model, TopDownModel::PointPrediction(_)));
    assert_eq!(model.model_type(), TopDownModelType::PointPrediction);
    match TopDownModelType::PointPrediction.default_selector() {
        TopDownSelector::RegionalPool {
            candidate_count: None,
            options,
        } => {
            let defaults = RegionalPoolOptions::default();
            assert_eq!(options.region_growth_rate, defaults.region_growth_rate);
            assert_eq!(
                options.minimum_tolerance_cutoff,
                defaults.minimum_tolerance_cutoff
            );
            assert_eq!(
                options.maximum_tolerance_cutoff,
                defaults.maximum_tolerance_cutoff
            );
            assert!(matches!(options.distance_metric, DistanceMetric::Euclidean));
            assert!(!options.retain_candidates);
        }
        other => panic!("default regional pool selector expected, got {other:?}"),
    }
}

/// One combined-limit round of each preset evaluates one design and records the evidence of its own sampler.
///
/// The response is `y = x` on `[0, 1]` with limits `[0.2, 0.6]`. Round 1 is not a split round of the default
/// cadence three, so it issues one combined-limit request.
///
/// Regression: the selector dispatch calls the wrong sampler, or the model forwarding breaks the fit, the
/// prediction, the update, or the snapshot of the preset model.
#[test]
fn top_down_presets_run_one_round_with_their_sampler_evidence() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for model_type in [
        TopDownModelType::Gaussian,
        TopDownModelType::PointPrediction,
    ] {
        let mut limit = match model_type {
            TopDownModelType::Gaussian => model_type.default_selector(),
            TopDownModelType::PointPrediction => TopDownSelector::regional_pool(Some(64)),
        };
        let mut strategy =
            ScheduledTopDownStrategy::new(ResponseLimits::broadcast(0.2, 0.6, 1).unwrap());
        strategy.limit_selector = Some(&mut limit);
        let options = LearningWorkflowOptions {
            run: LearningRunOptions {
                iterations: 1,
                ..Default::default()
            },
            ..LearningWorkflowOptions::top_down()
        };
        let mut copy_model = |model: &TopDownModel| Ok(model.clone());
        let mut callbacks = LearningWorkflowCallbacks {
            model_snapshotter: Some(&mut copy_model),
            ..LearningWorkflowCallbacks::<TopDownModel>::default()
        };
        let result = train_learning_workflow(
            || Ok(model_type.default_model()),
            |x: ArrayView2<'_, f64>| -> Result<Array2<f64>> { Ok(x.to_owned()) },
            &bounds,
            LearningWorkflowInitialization::Designs(array![[0.1], [0.4], [0.9]]),
            &mut strategy,
            &options,
            &mut callbacks,
            &mut ChaCha8Rng::seed_from_u64(0),
        )
        .unwrap();
        assert_eq!(result.evaluated_rows, 4, "{model_type:?}");
        let history = result.history.as_ref().unwrap();
        assert_eq!(history.len(), 1, "{model_type:?}");
        match (model_type, history[0].selections[0].evidence.as_ref()) {
            (TopDownModelType::Gaussian, Some(LearningSamplingEvidence::Optimal(diagnostics))) => {
                assert_eq!(diagnostics.trial_results.len(), 10);
            }
            (
                TopDownModelType::PointPrediction,
                Some(LearningSamplingEvidence::RegionalPool(diagnostics)),
            ) => assert_eq!(diagnostics.proposed_candidates, 64),
            (_, other) => panic!("{model_type:?} recorded the wrong sampler evidence: {other:?}"),
        }
        assert_eq!(result.model.as_ref().unwrap().model_type(), model_type);
    }
}
