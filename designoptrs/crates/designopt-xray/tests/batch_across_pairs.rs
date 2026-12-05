//! Check the optional evaluation in batches that span projection pairs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_xray::{
    BuiltinProjectionSampler, JobControl, MarkerCriterion, MeasuresEvaluator, NumericChannel,
    PanelRows, ProjectionResult, Result, XRayConfig, XRayDomain, XRayEvaluation, XRayEvaluator,
    XRaySession, compute_projections_in_parallel, compute_projections_reusing,
    compute_projections_with_sampler, demo, relabel_scope,
};
use ndarray::ArrayView2;

/// Return the demo configuration with the pairs [0, 1], [0, 2], [1, 2], and [1, 0], 16 samples per pair, batches of
/// 24 rows, and Random markers. The pair [1, 0] takes the samples of [0, 1], so three pairs draw samples.
fn small_demo(batch_across_pairs: bool) -> XRayConfig {
    let mut config = demo::configuration().unwrap();
    config.desired_pairs = vec![[0, 1], [0, 2], [1, 2], [1, 0]];
    config.samples_per_pair = 16;
    config.batch_size = 24;
    config.marker_criterion = Some(MarkerCriterion::Random);
    config.batch_across_pairs = batch_across_pairs;
    config
}

/// Evaluate the demo measures, add the first coordinate of each row as a numeric channel, and count the calls.
fn counting_model(calls: &mut usize) -> impl XRayEvaluator + '_ {
    move |samples: ArrayView2<'_, f64>, config: &XRayConfig| -> Result<XRayEvaluation> {
        *calls += 1;
        let mut output = MeasuresEvaluator {
            evaluator: demo::measures,
        }
        .evaluate(samples, config)?;
        let bytes = samples
            .column(0)
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        output.numeric_channels.insert(
            "first_coordinate".into(),
            NumericChannel::new(samples.nrows(), 1, "<f8".into(), bytes)?,
        );
        Ok(output)
    }
}

/// Compute the projections of `domain` with seed 7, and return the result and the evaluator calls.
fn run(domain: &XRayDomain) -> (ProjectionResult, usize) {
    let mut calls = 0;
    let result = compute_projections_with_sampler(
        domain,
        &mut counting_model(&mut calls),
        &mut BuiltinProjectionSampler,
        7,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    (result, calls)
}

/// Batches across pairs cut the evaluator calls and keep the samples, model output, labels, and markers.
#[test]
fn batches_across_pairs_cut_evaluator_calls_and_keep_every_row() {
    let (per_pair, per_pair_calls) = run(&XRayDomain::new(small_demo(false)).unwrap());
    let batched_domain = XRayDomain::new(small_demo(true)).unwrap();
    let (batched, batched_calls) = run(&batched_domain);
    // Each of the three drawn pairs needs one call; their 48 stacked rows need ceil(48 / 24) = 2 calls.
    assert_eq!((per_pair_calls, batched_calls), (3, 2));
    assert_eq!(batched.evaluation_batches, batched_calls);
    assert_eq!(batched.work_plan.evaluation_count, 48);
    for (old, new) in per_pair.projections.iter().zip(&batched.projections) {
        let (old, new) = (old.arrays(), new.arrays());
        assert_eq!(new.samples, old.samples);
        assert_eq!(new.performance_deficit, old.performance_deficit);
        assert_eq!(new.performance_measure, old.performance_measure);
        assert_eq!(new.numeric_channels, old.numeric_channels);
        assert_eq!(new.score, old.score);
        assert_eq!(new.is_good_performance, old.is_good_performance);
        assert_eq!(new.violated_requirement, old.violated_requirement);
        assert_eq!(new.chunk_lengths.iter().sum::<usize>(), 16);
        assert_eq!(new.batch_metadata.len(), new.chunk_lengths.len());
    }
    // The pair [0, 2] holds rows 16 to 31 of the stack, so the batch boundary at row 24 cuts it.
    assert_eq!(batched.projections[1].arrays().chunk_lengths, vec![8, 8]);
    // The record checks of a commit accept the batches, also after a session file round trip.
    let mut session = XRaySession::new(batched_domain);
    session.commit_projections(batched).unwrap();
    XRaySession::from_session_json(
        &session.session_json().unwrap(),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
}

/// More workers run the serial batched loop, and a reusing run copies the pairs of a batched run.
#[test]
fn batches_across_pairs_stay_serial_and_admit_reuse() {
    let mut config = small_demo(true);
    config.reuse_unchanged_projections = true;
    // Batches of 25 rows give pair [0, 2] the chunks [9, 7], so a wrong first row shows.
    config.batch_size = 25;
    let mut session = XRaySession::new(XRayDomain::new(config).unwrap());
    let (serial, _) = run(&session.domain);
    let mut calls = 0;
    let more_evaluators = || -> Result<Box<dyn XRayEvaluator + Send>> {
        panic!("a batched run makes no second model instance")
    };
    let parallel = compute_projections_in_parallel(
        &session.domain,
        &mut MeasuresEvaluator {
            evaluator: demo::measures,
        },
        &more_evaluators,
        7,
        &JobControl::new(30.0).unwrap(),
        WorkerCount::new(4).unwrap(),
    )
    .unwrap();
    assert_eq!(parallel.evaluation_batches, serial.evaluation_batches);
    for (one, other) in serial.projections.iter().zip(&parallel.projections) {
        assert_eq!(one.arrays().samples, other.arrays().samples);
    }
    session.commit_projections(serial).unwrap();
    let mut edited = session.domain.config().clone();
    edited.variables[0].box_upper = 0.1;
    session.domain.replace_config(edited).unwrap();
    let reused = compute_projections_reusing(
        &session.domain,
        &mut counting_model(&mut calls),
        &mut BuiltinProjectionSampler,
        session.projection_result().unwrap(),
        5,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    // Pairs [0, 1] and [0, 2] show the edited variable and keep their rows; [1, 2] is drawn again.
    assert_eq!(reused.reused.as_ref().unwrap().copied_pairs(), 2);
    assert_eq!((calls, reused.evaluation_batches), (1, 1));
    // The copied pair [0, 2] keeps the chunks of its batched run.
    assert_eq!(reused.projections[1].arrays().chunk_lengths, vec![9, 7]);
    // Pair [0, 2] starts at row 0 or 16 of its run, so the chunks [12, 4] cannot come from a run.
    let mut unreachable = reused.clone();
    let PanelRows::Sampled(arrays) = &mut unreachable.projections[1].rows else {
        panic!("a model projection owns its arrays");
    };
    arrays.chunk_lengths = vec![12, 4];
    assert!(session.commit_projections(unreachable).is_err());
    // Pair [1, 0] takes the samples of the copied pair [0, 1], so it must keep its chunks [16].
    let mut unreachable = reused.clone();
    let PanelRows::Sampled(arrays) = &mut unreachable.projections[3].rows else {
        panic!("a model projection owns its arrays");
    };
    arrays.chunk_lengths = vec![9, 7];
    arrays.batch_metadata = std::sync::Arc::new(vec![arrays.batch_metadata[0].clone(); 2]);
    assert!(session.commit_projections(unreachable).is_err());
    session.commit_projections(reused).unwrap();
}

/// A relabel refuses retained projections whose batch mode differs, because their batch records belong to it.
#[test]
fn relabel_refuses_a_changed_batch_mode() {
    let mut domain = XRayDomain::new(small_demo(false)).unwrap();
    let (previous, _) = run(&domain);
    domain.replace_config(small_demo(true)).unwrap();
    let error = relabel_scope(&domain, &previous, true).unwrap_err();
    assert!(error.to_string().contains("batch_across_pairs"), "{error}");
}
