//! Check that a box-bound edit can keep the model projections whose sampling box did not change.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result as CoreResult;
use designopt_xray::{
    BuiltinProjectionSampler, JobControl, MeasureResponse, MeasuresEvaluator, ProjectionResult,
    XRayConfig, XRayDomain, XRaySession, compute_projections, compute_projections_reusing, demo,
    reusable_pairs,
};
use ndarray::ArrayView2;
use std::sync::Arc;

/// Return the demo configuration (pairs [0, 1], [0, 2], [1, 2]) with small panels, three evaluator batches per pair,
/// and projection reuse on.
fn small_demo() -> XRayConfig {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 48;
    config.batch_size = 20;
    config.reuse_unchanged_projections = true;
    config
}

/// Set the upper box bound of variable `variable` of the live domain.
fn edit_box(session: &mut XRaySession, variable: usize, upper: f64) {
    let mut config = session.domain.config().clone();
    config.variables[variable].box_upper = upper;
    session.domain.replace_config(config).unwrap();
}

/// Run a reusing update of `session` with `seed`, and return the result and the model rows.
fn reusing_run(session: &XRaySession, seed: u64) -> (ProjectionResult, usize) {
    let mut rows = 0;
    let mut evaluator = MeasuresEvaluator {
        evaluator: |samples: ArrayView2<'_, f64>,
                    parameters: &[f64]|
         -> CoreResult<MeasureResponse> {
            rows += samples.nrows();
            demo::measures(samples, parameters)
        },
    };
    let previous = session.projection_result().unwrap();
    let result = compute_projections_reusing(
        &session.domain,
        &mut evaluator,
        &mut BuiltinProjectionSampler,
        previous,
        seed,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    (result, rows)
}

/// A box edit of one variable reuses the pairs that show it, records their source runs, and the session keeps that evidence.
#[test]
fn box_edit_keeps_the_pairs_that_show_every_edited_variable() {
    let mut session = XRaySession::new(XRayDomain::new(small_demo()).unwrap());
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let first = compute_projections(
        &session.domain,
        &mut model,
        11,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    session.commit_projections(first.clone()).unwrap();

    edit_box(&mut session, 0, 0.1);
    let previous = session.projection_result().unwrap();
    assert_eq!(
        reusable_pairs(&session.domain, previous).unwrap(),
        vec![true, true, false]
    );
    let (result, rows) = reusing_run(&session, 5);
    assert_eq!(rows, 48);
    assert_eq!(result.sampling.calls, 1);
    assert_eq!(result.evaluation_batches, 3);
    assert_eq!(result.work_plan.evaluation_count, 48);
    for pair in [0, 1] {
        assert!(Arc::ptr_eq(
            &result.projections[pair].arrays().samples,
            &first.projections[pair].arrays().samples
        ));
    }
    let record = result.reused.clone().unwrap();
    assert_eq!(record.sources.len(), 1);
    assert_eq!(record.sources[0].pairs, vec![0, 1]);
    assert_eq!(record.sources[0].seed, 11);
    assert_eq!(
        *record.sources[0].numerical_configuration,
        *first.producing_configuration.numerical_configuration
    );
    // The evaluated pair takes the first values of the stream, so it differs from a full run.
    let full = compute_projections(
        &session.domain,
        &mut model,
        5,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    assert_ne!(
        result.projections[2].arrays().samples,
        full.projections[2].arrays().samples
    );
    // A record that names a run with another hidden box is rejected.
    let mut tampered = result.clone();
    let mut other = session.domain.config().clone();
    other.variables[2].box_upper = 0.2;
    tampered.reused.as_mut().unwrap().sources[0].numerical_configuration =
        Arc::from(other.numerical_configuration().unwrap());
    assert!(session.commit_projections(tampered).is_err());
    session.commit_projections(result).unwrap();

    // Pair [0, 1] shows variable 1 too, so it keeps the draw of the first run. Pair [1, 2] keeps
    // the draw of the second run. Only pair [0, 2] is drawn again.
    edit_box(&mut session, 1, 0.1);
    let (result, rows) = reusing_run(&session, 6);
    assert_eq!(rows, 48);
    let sources = &result.reused.as_ref().unwrap().sources;
    assert_eq!(sources.len(), 2);
    assert_eq!((sources[0].pairs.clone(), sources[0].seed), (vec![0], 11));
    assert_eq!((sources[1].pairs.clone(), sources[1].seed), (vec![2], 5));
    session.commit_projections(result).unwrap();
    let restored = XRaySession::from_session_json(
        &session.session_json().unwrap(),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert!(restored.projections_current());
    assert_eq!(
        restored.projection_result().unwrap().reused,
        session.projection_result().unwrap().reused
    );
}

/// Reuse needs its option and the same evaluator batches, and an edit of any input other than the box bounds refuses
/// it, each with a reason.
#[test]
fn reuse_refuses_an_edit_other_than_the_box_bounds() {
    let mut session = XRaySession::new(XRayDomain::new(small_demo()).unwrap());
    let mut model = MeasuresEvaluator {
        evaluator: demo::measures,
    };
    let first = compute_projections(
        &session.domain,
        &mut model,
        11,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    session.commit_projections(first).unwrap();
    edit_box(&mut session, 0, 0.1);
    let refusal = |session: &mut XRaySession, edit: fn(&mut XRayConfig)| {
        let mut config = session.domain.config().clone();
        edit(&mut config);
        session.domain.replace_config(config).unwrap();
        let error = reusable_pairs(&session.domain, session.projection_result().unwrap());
        let mut config = session.domain.config().clone();
        edit(&mut config);
        session.domain.replace_config(config).unwrap();
        error.unwrap_err().to_string()
    };
    let flip_reuse: fn(&mut XRayConfig) =
        |config| config.reuse_unchanged_projections = !config.reuse_unchanged_projections;
    assert!(refusal(&mut session, flip_reuse).contains("reuse_unchanged_projections is off"));
    let flip_batches: fn(&mut XRayConfig) =
        |config| config.batch_across_pairs = !config.batch_across_pairs;
    assert!(refusal(&mut session, flip_batches).contains("evaluation batches changed"));
    let mut config = session.domain.config().clone();
    config.parameters[0].value = 2.0;
    session.domain.replace_config(config).unwrap();
    let error = reusable_pairs(&session.domain, session.projection_result().unwrap()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("inputs other than the box bounds changed")
    );
}
