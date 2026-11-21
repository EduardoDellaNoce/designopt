//! Protect sampling, rejection, configuration freshness, and cooperative stopping behavior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation};
use designopt_xray::{
    JobControl, MeasureResponse, MeasuresEvaluator, QuantityOfInterest, XRayConfig, XRayDomain,
    XRayError, XRayEvaluation, XRaySession, compute_optimization, compute_projections, demo,
};
use ndarray::{Array2, ArrayView2, array};

/// Return a small three-variable domain with one selected pair and a fixed hidden coordinate.
fn fixed_hidden_domain() -> XRayDomain {
    let mut config = demo::configuration().unwrap();
    config.desired_pairs = vec![[0, 1]];
    config.samples_per_pair = 48;
    config.batch_size = 11;
    config.variables[2].box_lower = 0.25;
    config.variables[2].box_upper = 0.25;
    XRayDomain::new(config).unwrap()
}

/// Projected coordinates span the design space while hidden coordinates remain inside the selected solution box.
#[test]
fn projection_sampling_preserves_hidden_box_and_native_seed() {
    let domain = fixed_hidden_domain();
    let mut evaluator = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let first =
        compute_projections(&domain, &mut evaluator, 7, &JobControl::new(30.0).unwrap()).unwrap();
    let second =
        compute_projections(&domain, &mut evaluator, 7, &JobControl::new(30.0).unwrap()).unwrap();
    assert_eq!(
        first.projections[0].arrays().samples,
        second.projections[0].arrays().samples
    );
    assert_eq!(first.evaluation_batches, 5);
    let arrays = first.projections[0].arrays();
    let samples = &arrays.samples;
    assert!(samples.column(2).iter().all(|&x| x == 0.25));
    assert!(samples.column(0).iter().any(|&x| x < -0.3));
    assert!(samples.column(0).iter().any(|&x| x > 0.3));
    assert_eq!(arrays.performance_measure.as_ref().unwrap().dim(), (48, 2));
}

/// Inactive quantities remove ordinary violations and preserve explicit model rejection independently of activation.
#[test]
fn inactive_requirement_cannot_hide_rejected_model_rows() {
    let mut config = demo::configuration().unwrap();
    config.desired_pairs = vec![[0, 1]];
    config.samples_per_pair = 2;
    config.batch_size = 2;
    config.quantities = vec![QuantityOfInterest::new("response", f64::NEG_INFINITY, 1.0).unwrap()];
    config.quantities[0].active = false;
    let domain = XRayDomain::new(config).unwrap();
    let mut evaluator = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        designopt_xray::Result::Ok(XRayEvaluation::deficits(DesignEvaluation::new(
            array![[2.0], [f64::INFINITY]],
            Array2::zeros((samples.nrows(), 0)),
        )?))
    };
    let result =
        compute_projections(&domain, &mut evaluator, 2, &JobControl::new(30.0).unwrap()).unwrap();
    let p = &result.projections[0];
    let arrays = p.arrays();
    assert_eq!(*arrays.is_good_performance, vec![true, false]);
    assert_eq!(*arrays.model_rejected, vec![false, true]);
    assert_eq!(*arrays.violated_requirement, vec![None, None]);
    assert_eq!(arrays.performance_deficit[(0, 0)], 2.0);
    assert_eq!(p.performance_active, vec![false]);
}

/// Session edits preserve earlier evidence as historical and reject late results without partial replacement.
#[test]
fn changed_inputs_reject_late_result_and_cached_selection() {
    let domain = fixed_hidden_domain();
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let result =
        compute_projections(&domain, &mut model, 3, &JobControl::new(30.0).unwrap()).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result.clone()).unwrap();
    let point = result.projections[0].sample_row(0);
    let selected = session.select_nearest(0, point[0], point[1]).unwrap();
    assert_eq!(selected.sample_index, 0);
    let changed = DesignBox::new(array![-0.2, -0.2, 0.25], array![0.2, 0.2, 0.25]).unwrap();
    session.domain.set_solution_box(&changed).unwrap();
    assert!(!session.projections_current());
    assert!(matches!(
        session.commit_projections(result),
        Err(XRayError::StaleResult)
    ));
    assert!(matches!(
        session.select_nearest(0, 0.0, 0.0),
        Err(XRayError::StaleResult)
    ));
    assert_eq!(session.projection_result().unwrap().seed, 3);
}

/// Cancellation and elapsed-time limits discard work even when the check follows a completed model call.
#[test]
fn cancellation_and_deadline_reject_late_model_outputs() {
    let domain = fixed_hidden_domain();
    let control = JobControl::new(30.0).unwrap();
    let cancel = control.clone();
    let mut model = move |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        cancel.cancel();
        Ok(XRayEvaluation::deficits(DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 2)),
            Array2::zeros((samples.nrows(), 0)),
        )?))
    };
    assert!(matches!(
        compute_projections(&domain, &mut model, 1, &control),
        Err(XRayError::Cancelled)
    ));
    let control = JobControl::new(0.001).unwrap();
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        std::thread::sleep(std::time::Duration::from_millis(3));
        Ok(XRayEvaluation::deficits(DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 2)),
            Array2::zeros((samples.nrows(), 0)),
        )?))
    };
    assert!(matches!(
        compute_projections(&domain, &mut model, 1, &control),
        Err(XRayError::DeadlineExceeded)
    ));
}

/// Schema changes fail before the session can accept mixed raw-channel evidence.
#[test]
fn changing_optional_output_channels_is_an_evaluation_error() {
    let domain = fixed_hidden_domain();
    let mut calls = 0;
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        calls += 1;
        let mut output = XRayEvaluation::deficits(DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 2)),
            Array2::zeros((samples.nrows(), 0)),
        )?);
        if calls == 1 {
            output.performance_measure = Some(Array2::zeros((samples.nrows(), 2)));
        }
        Ok(output)
    };
    assert!(matches!(
        compute_projections(&domain, &mut model, 1, &JobControl::new(30.0).unwrap()),
        Err(XRayError::InvalidInput(_))
    ));
}

/// Native box SSO uses the same model interface and installs its candidate only during a current commit.
#[test]
fn native_optimization_commits_candidate_and_preserves_truthful_termination() {
    let mut config = demo::configuration().unwrap();
    let options = config
        .optimization_options
        .get_or_insert_with(Default::default);
    options.number_samples = 20;
    options.maximum_exploration_iterations = Some(1);
    options.maximum_consolidation_iterations = Some(1);
    config.samples_per_pair = 16;
    let domain = XRayDomain::new(config).unwrap();
    let before = domain.config().solution_box().unwrap();
    let mut model = MeasuresEvaluator {
        evaluator: |samples: ArrayView2<'_, f64>, _params: &[f64]| {
            Ok(MeasureResponse::performance_only(Array2::zeros((
                samples.nrows(),
                2,
            ))))
        },
    };
    let result =
        compute_optimization(&domain, &mut model, 4, &JobControl::new(30.0).unwrap()).unwrap();
    assert_eq!(result.evaluated_rows, 40);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(domain.config().solution_box().unwrap(), before);
    let expected = result.candidate_box().unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_optimization(result).unwrap();
    assert_eq!(session.domain.config().solution_box().unwrap(), expected);
    assert!(session.optimization_current());
}

/// The common bad class (`marker_criterion` `None`) computes exactly as `Some(Worst)`: with the same seed, every row
/// has the same labels and violated requirement. A switch of the committed configuration from `Some(Worst)` to
/// `None` keeps the projections current, because only the display of the bad classes changes.
/// Fixture: the demo configuration with 32 samples per pair and seed 5.
/// Regression: the common-color display changes the computed classes, or makes evidence stale.
#[test]
fn common_marker_criterion_computes_worst_and_keeps_evidence_current() {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 32;
    assert_eq!(
        config.marker_criterion,
        Some(designopt_xray::MarkerCriterion::Worst)
    );
    let mut common = config.clone();
    common.marker_criterion = None;
    let compute = |config: XRayConfig| {
        let domain = XRayDomain::new(config).unwrap();
        let mut model = MeasuresEvaluator {
            evaluator: demo::measures,
        };
        let result =
            compute_projections(&domain, &mut model, 5, &JobControl::new(30.0).unwrap()).unwrap();
        (domain, result)
    };
    let (domain, worst) = compute(config);
    let (_, none) = compute(common.clone());
    let mut bad_rows = 0;
    for (a, b) in worst.projections.iter().zip(&none.projections) {
        assert_eq!(a.len(), b.len());
        for row in 0..a.len() {
            assert_eq!(a.row_labels(row), b.row_labels(row));
            bad_rows += usize::from(a.row_labels(row).violated_requirement.is_some());
        }
    }
    assert!(bad_rows > 0, "the fixture needs bad samples");
    let mut session = XRaySession::new(domain);
    session.commit_projections(worst).unwrap();
    session.domain.replace_config(common).unwrap();
    assert!(session.projections_current());
}

/// The configuration that the window displays (`with_display_from` of the producing configuration and the live one)
/// takes the live marker criterion when both compute with the same rule: a switch from `Some(Worst)` to `None`
/// shows the common bad class, and a switch from `None` to `Some(Worst)` shows the requirement classes again, both
/// without a new computation. `Some(Random)` computes other markers, so the producing criterion stays.
/// Fixture: the demo configuration, with only the marker criterion changed.
/// Regression: after a switch between `Some(Worst)` and `None`, the plots and the legend of the window keep the
/// classes of the producing criterion.
#[test]
fn displayed_marker_criterion_follows_a_switch_between_worst_and_none() {
    use designopt_xray::MarkerCriterion::{Random, Worst};
    let config = demo::configuration().unwrap();
    for (producing, live, displayed) in [
        (Some(Worst), None, None),
        (None, Some(Worst), Some(Worst)),
        (Some(Worst), Some(Random), Some(Worst)),
        (None, Some(Random), None),
    ] {
        let mut produced = config.clone();
        produced.marker_criterion = producing;
        let mut current = config.clone();
        current.marker_criterion = live;
        assert_eq!(
            produced.with_display_from(&current).marker_criterion,
            displayed,
            "producing {producing:?}, live {live:?}"
        );
    }
}
