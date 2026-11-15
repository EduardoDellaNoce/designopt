//! Protect request admission, raw projection evidence, mandatory physical feasibility, and exact work diagnostics.
//!
//! Small native fixtures exercise the target decisions without sampling oversized studies or opening a GUI.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignEvaluation;
use designopt_xray::{
    JobControl, JobKind, NumericChannel, QuantityOfInterest, XRayConfig, XRayDomain,
    XRayEvaluation, XRaySession, XRayWorker, compute_projections, demo, plan_optimization,
};
use ndarray::{Array2, ArrayView2};
use std::sync::Arc;

/// Reject oversized work at the request boundary and before a background worker starts.
#[test]
fn oversized_projection_configuration_stays_editable_until_submission() {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 666_667;
    let mut domain = XRayDomain::new(config).unwrap();
    let mut worker = XRayWorker::default();
    let registry = demo::registry().unwrap();
    assert!(
        worker
            .start(JobKind::Projections, &domain, &registry, 0)
            .is_err()
    );
    assert!(!worker.is_busy());
    let mut calls = 0;
    let mut evaluator = |_: ArrayView2<'_, f64>, _: &XRayConfig| {
        calls += 1;
        designopt_xray::Result::<XRayEvaluation>::Err(designopt_xray::XRayError::InvalidInput(
            "forbidden evaluator call".into(),
        ))
    };
    assert!(
        compute_projections(&domain, &mut evaluator, 0, &JobControl::new(30.0).unwrap()).is_err()
    );
    assert_eq!(calls, 0);
    let mut replacement = domain.config().clone();
    replacement.desired_pairs = vec![[0, 1]];
    replacement.samples_per_pair = 1_000_000;
    domain.replace_config(replacement).unwrap();
    assert_eq!(
        domain.config().plan_workload().unwrap().sample_count,
        1_000_000
    );
}

/// Keep raw margins, ignore physical activation, and retain complete batch payloads and exact integer channels.
#[test]
fn raw_margins_physical_labels_and_batch_metadata_stay_aligned() {
    let mut config = demo::configuration().unwrap();
    config.desired_pairs = vec![[0, 1]];
    config.samples_per_pair = 3;
    config.batch_size = 1;
    config.quantities[0].active = false;
    let mut physical = QuantityOfInterest::new("physical", f64::NEG_INFINITY, 0.0).unwrap();
    physical.active = false;
    config.physical_quantities = vec![physical];
    let domain = XRayDomain::new(config).unwrap();
    let mut batch = 0usize;
    let mut evaluator = |samples: ArrayView2<'_, f64>, _: &XRayConfig| {
        batch += 1;
        let mut result = XRayEvaluation::deficits(DesignEvaluation::new(
            Array2::from_shape_fn(
                (samples.nrows(), 2),
                |(_, column)| if column == 0 { 2.0 } else { -0.5 },
            ),
            Array2::from_elem((samples.nrows(), 1), 0.5),
        )?);
        result.numeric_channels.insert(
            "custom_integer".into(),
            NumericChannel::new(
                1,
                1,
                "<u8".into(),
                (9_007_199_254_740_993u64 + batch as u64)
                    .to_le_bytes()
                    .to_vec(),
            )?,
        );
        result.metadata.portable =
            serde_json::json!({"batch": batch, "uncertainty": samples[(0, 0)] * 10.0});
        result.metadata.retained_payload_present = true;
        result.metadata.retained = Some(Arc::new(format!("payload-{batch}")));
        Ok(result)
    };
    let result =
        compute_projections(&domain, &mut evaluator, 4, &JobControl::new(30.0).unwrap()).unwrap();
    assert_eq!(result.evaluation_batches, 3);
    assert_eq!(result.work_plan.figure_count, 1);
    assert_eq!(result.work_plan.retained_numeric_bytes, 3 * (3 * 8 + 8));
    assert_eq!(result.projections[0].performance_active, vec![false, true]);
    let projection = result.projections[0].arrays();
    assert_eq!(projection.performance_deficit[(0, 0)], 2.0);
    assert_eq!(*projection.is_good_performance, vec![true; 3]);
    assert_eq!(*projection.is_physically_feasible, vec![false; 3]);
    assert_eq!(projection.chunk_lengths, vec![1; 3]);
    assert_eq!(
        projection.batch_metadata[2]
            .retained
            .as_ref()
            .unwrap()
            .downcast_ref::<String>()
            .unwrap(),
        "payload-3"
    );
    assert_eq!(
        u64::from_le_bytes(
            projection.numeric_channels["custom_integer"].bytes[..8]
                .try_into()
                .unwrap()
        ),
        9_007_199_254_740_994
    );
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    let restored = XRaySession::from_session_json(
        &session.session_json().unwrap(),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    let arrays = restored.projection_result().unwrap().projections[0].arrays();
    let metadata = &arrays.batch_metadata[2];
    assert!(metadata.retained_payload_present);
    assert!(metadata.retained.is_none());
    assert_eq!(metadata.portable["batch"], 3);
}

/// Evaluation caps bound scheduled rows without changing phase iteration limits or largest scheduled batch.
#[test]
fn optimization_plan_keeps_iteration_limits_and_caps_only_planned_rows() {
    let mut config = demo::configuration().unwrap();
    config.samples_per_pair = 666_667;
    let options = config
        .optimization_options
        .get_or_insert_with(Default::default);
    options.maximum_exploration_iterations = Some(2);
    options.maximum_consolidation_iterations = Some(1);
    options.exploration_samples = vec![10, 20];
    options.consolidation_samples = vec![30];
    options.maximum_function_evaluations = Some(25);
    let plan = plan_optimization(&config).unwrap();
    assert_eq!(
        (plan.exploration_iterations, plan.consolidation_iterations),
        (2, 1)
    );
    assert_eq!(plan.evaluation_count, 25);
    assert_eq!(plan.largest_batch_size, 30);
}
