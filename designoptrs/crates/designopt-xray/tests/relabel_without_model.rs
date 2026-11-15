//! Check that retained model samples can be relabeled after activation and limit edits without a model call.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_xray::{
    JobControl, MeasuresEvaluator, ProjectionResult, RelabelScope, XRayConfig, XRayDomain,
    XRaySession, compute_projections, demo, relabel_projections, relabel_scope,
};

/// Return the demo configuration with small panels and several evaluator batches per pair.
fn small_demo() -> XRayConfig {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 48;
    config.batch_size = 20;
    config
}

/// Run the demo model on `domain` with a fixed seed.
fn model_run(domain: &XRayDomain) -> ProjectionResult {
    let mut evaluator = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    compute_projections(domain, &mut evaluator, 11, &JobControl::new(30.0).unwrap()).unwrap()
}

/// Assert that two results hold the same samples, deficits, labels, and markers in every panel.
fn assert_same_panels(left: &ProjectionResult, right: &ProjectionResult) {
    assert_eq!(left.projections.len(), right.projections.len());
    for (left, right) in left.projections.iter().zip(&right.projections) {
        assert_eq!(left.performance_active, right.performance_active);
        let (a, b) = (left.arrays(), right.arrays());
        assert_eq!(a.samples, b.samples);
        assert_eq!(a.performance_deficit, b.performance_deficit);
        assert_eq!(a.physical_deficit, b.physical_deficit);
        assert_eq!(a.score, b.score);
        assert_eq!(a.is_good_performance, b.is_good_performance);
        assert_eq!(a.is_physically_feasible, b.is_physically_feasible);
        assert_eq!(a.model_rejected, b.model_rejected);
        assert_eq!(a.violated_requirement, b.violated_requirement);
    }
}

/// A relabel after an activation edit, and then after a limit edit of a model with
/// limit-independent measures, gives the labels of a new model run on the same samples, with no
/// model call. The record keeps the counts and configuration of the model run, the session accepts
/// it as current evidence, and a saved session restores it. This protects the reuse of the raw
/// deficits and raw measures, and the truthful description of the earlier model run.
#[test]
fn relabel_after_activation_and_limit_edits_matches_a_new_model_run() {
    let mut session = XRaySession::new(XRayDomain::new(small_demo()).unwrap());
    let first = model_run(&session.domain);
    session.commit_projections(first.clone()).unwrap();

    let mut config = session.domain.config().clone();
    config.quantities[0].active = false;
    session.domain.replace_config(config).unwrap();
    let previous = session.projection_result().unwrap().clone();
    assert_eq!(
        relabel_scope(&session.domain, &previous, false).unwrap(),
        RelabelScope::Labels
    );
    let control = JobControl::new(30.0).unwrap();
    let relabeled = relabel_projections(
        &session.domain,
        &previous,
        RelabelScope::Labels,
        0,
        &control,
    )
    .unwrap();
    assert_eq!(control.progress().unwrap().evaluated_rows, 0);
    assert_same_panels(&relabeled, &model_run(&session.domain));
    session.commit_projections(relabeled).unwrap();

    let mut config = session.domain.config().clone();
    config.quantities[1].upper = 0.2;
    session.domain.replace_config(config).unwrap();
    let previous = session.projection_result().unwrap().clone();
    assert!(relabel_scope(&session.domain, &previous, false).is_err());
    let relabeled = relabel_projections(
        &session.domain,
        &previous,
        RelabelScope::LabelsAndLimits,
        0,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    assert_same_panels(&relabeled, &model_run(&session.domain));
    let record = relabeled.relabel.clone().unwrap();
    assert_eq!(record.scope, RelabelScope::LabelsAndLimits);
    assert_eq!(
        *record.model_numerical_configuration,
        *first.producing_configuration.numerical_configuration
    );
    assert_eq!(relabeled.seed, first.seed);
    assert_eq!(relabeled.evaluation_batches, first.evaluation_batches);
    session.commit_projections(relabeled).unwrap();

    let restored = XRaySession::from_session_json(
        &session.session_json().unwrap(),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert!(restored.projections_current());
    assert_eq!(
        restored
            .projection_result()
            .unwrap()
            .relabel
            .as_ref()
            .unwrap()
            .scope,
        RelabelScope::LabelsAndLimits
    );
}

/// A bound edit changes the sampling box, so the retained samples cannot describe it, and a
/// relabel is refused with a reason. This protects against labels for samples that the current
/// inputs would not draw.
#[test]
fn relabel_refuses_an_edit_that_needs_new_samples() {
    let mut domain = XRayDomain::new(small_demo()).unwrap();
    let previous = model_run(&domain);
    let mut config = domain.config().clone();
    config.variables[0].box_upper = 0.1;
    domain.replace_config(config).unwrap();
    let error = relabel_projections(
        &domain,
        &previous,
        RelabelScope::LabelsAndLimits,
        0,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("changed since the samples were drawn")
    );
}
