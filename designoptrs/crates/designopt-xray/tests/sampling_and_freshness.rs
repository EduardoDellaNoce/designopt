//! Protect selectable sample policies, numerical freshness, and declared collaborator input snapshots.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation};
use designopt_xray::{
    DesignVariable, EvaluatorRegistry, InputProvider, InputSnapshot, JobControl, PredictionWork,
    ProjectionSampler, ProjectionSampling, QuantityOfInterest, SamplingOutcome, XRayConfig,
    XRayDomain, XRayError, XRayEvaluation, XRaySession, compute_optimization, compute_projections,
    compute_projections_with_sampler,
};
use ndarray::{Array2, ArrayView2};
use rand::RngCore;
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

/// Construct one displayed pair and one hidden coordinate, with distinct outer and solution intervals.
fn projection_domain() -> XRayDomain {
    let variables = vec![
        DesignVariable::new("x", 0.0, 10.0, 4.0, 6.0).unwrap(),
        DesignVariable::new("y", -1.0, 1.0, -0.2, 0.2).unwrap(),
        DesignVariable::new("hidden", 0.0, 8.0, 2.0, 6.0).unwrap(),
    ];
    let quantities = vec![QuantityOfInterest::new("quality", f64::NEG_INFINITY, 0.0).unwrap()];
    let mut config =
        XRayConfig::with_pairs(variables, quantities, "test.model", vec![[0, 1]]).unwrap();
    config.samples_per_pair = 8;
    config.batch_size = 3;
    let options = config
        .optimization_options
        .get_or_insert_with(Default::default);
    options.number_samples = 8;
    options.maximum_exploration_iterations = Some(1);
    options.maximum_consolidation_iterations = Some(1);
    XRayDomain::new(config).unwrap()
}

/// Return one signed deficit per design, with no physical requirement columns.
fn response(samples: ArrayView2<'_, f64>, value: f64) -> designopt_xray::Result<XRayEvaluation> {
    Ok(XRayEvaluation::deficits(DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), value),
        Array2::zeros((samples.nrows(), 0)),
    )?))
}

/// A sampler that screens its repeated interval point through an actual native predictor call.
struct ControlledSampler {
    predictor_rows: usize,
    predictor_batches: usize,
}
impl ControlledSampler {
    /// Predict the squared coordinate norm and retain actual work counts. Return one finite scalar response per sample.
    fn predict(&mut self, samples: ArrayView2<'_, f64>) -> Array2<f64> {
        self.predictor_rows += samples.nrows();
        self.predictor_batches += 1;
        Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
            samples.row(row).iter().map(|x| x * x).sum()
        })
    }
}
impl ProjectionSampler for ControlledSampler {
    /// Repeat the configured interval fraction, screen it, and report exactly the completed predictor work.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        _rng: &mut dyn RngCore,
        configuration: &ProjectionSampling,
        control: &JobControl,
    ) -> designopt_xray::Result<SamplingOutcome> {
        control.check()?;
        let fraction = configuration.options["fraction"].as_f64().unwrap();
        let samples = Array2::from_shape_fn((count, bounds.dimension()), |(_, column)| {
            bounds.lower()[column] * (1.0 - fraction) + bounds.upper()[column] * fraction
        });
        let prediction = self.predict(samples.view());
        assert!(prediction.iter().all(|value| value.is_finite()));
        control.check()?;
        Ok(SamplingOutcome {
            samples,
            prediction_work: Some(PredictionWork {
                rows: count,
                batches: 1,
            }),
        })
    }
}

/// Custom options control every coordinate, hidden coordinates use solution bounds, and prediction counts remain separate.
#[test]
fn quarter_interval_policy_preserves_hidden_bounds_and_actual_predictor_work() {
    let mut domain = projection_domain();
    let mut config = domain.config().clone();
    config.projection_sampling = ProjectionSampling {
        id: "quarter".into(),
        version: "2".into(),
        options: json!({"fraction":0.25}),
    };
    domain.replace_config(config).unwrap();
    domain
        .set_evaluator_input_provider(Some(Arc::new(|| {
            InputSnapshot::new("constant-v1", json!({}), true)
        })))
        .unwrap();
    let mut sampler = ControlledSampler {
        predictor_rows: 0,
        predictor_batches: 0,
    };
    let mut evaluated_rows = 0;
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        evaluated_rows += samples.nrows();
        response(samples, -1.0)
    };
    let control = JobControl::new(30.0).unwrap();
    let result =
        compute_projections_with_sampler(&domain, &mut model, &mut sampler, 3, &control).unwrap();
    for row in result.projections[0].arrays().samples.rows() {
        assert_eq!(row.to_vec(), vec![2.5, -0.5, 3.0]);
    }
    assert_eq!(evaluated_rows, 8);
    assert_eq!(result.evaluation_batches, 3);
    assert_eq!(result.sampling.calls, 1);
    assert_eq!(result.sampling.returned_rows, 8);
    assert_eq!(
        result.sampling.prediction_work,
        Some(PredictionWork {
            rows: sampler.predictor_rows,
            batches: sampler.predictor_batches
        })
    );
    assert_eq!(control.progress().unwrap().sampling, result.sampling);
    assert_eq!(
        result.configuration.projection_sampling.options["fraction"],
        0.25
    );
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    assert!(
        !session
            .projections_configuration_status()
            .unwrap()
            .provenance_verifiable
    );
    let mut config = session.domain.config().clone();
    config.projection_sampling = ProjectionSampling::default();
    session.domain.replace_config(config).unwrap();
    let changed = session.projections_configuration_status().unwrap();
    assert!(changed.inputs_changed);
    assert!(!changed.provenance_verifiable);
}

/// Wrong row count, width, nonfinite values, and hidden-coordinate escape all fail before any model callback.
#[test]
fn malformed_sampler_returns_and_cancelled_sampling_never_reach_the_model() {
    let domain = projection_domain();
    let calls = AtomicUsize::new(0);
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        calls.fetch_add(1, Ordering::SeqCst);
        response(samples, -1.0)
    };
    for malformed in 0..4 {
        let mut sampler = |bounds: &DesignBox,
                           count: usize,
                           _rng: &mut dyn RngCore,
                           _options: &ProjectionSampling,
                           _control: &JobControl| {
            let rows = if malformed == 0 { count - 1 } else { count };
            let columns = bounds.dimension() + usize::from(malformed == 1);
            let mut samples = Array2::from_shape_fn((rows, columns), |(_, column)| {
                if column < bounds.dimension() {
                    (bounds.lower()[column] + bounds.upper()[column]) * 0.5
                } else {
                    0.0
                }
            });
            if malformed == 2 {
                samples[(0, 0)] = f64::NAN;
            }
            if malformed == 3 {
                samples[(0, 2)] = bounds.upper()[2] + 1.0;
            }
            Ok(samples)
        };
        assert!(matches!(
            compute_projections_with_sampler(
                &domain,
                &mut model,
                &mut sampler,
                0,
                &JobControl::new(30.0).unwrap()
            ),
            Err(XRayError::InvalidInput(_))
        ));
    }
    let mut cancel_sampler = |bounds: &DesignBox,
                              count: usize,
                              _rng: &mut dyn RngCore,
                              _options: &ProjectionSampling,
                              control: &JobControl| {
        let samples = Array2::from_shape_fn((count, bounds.dimension()), |(_, column)| {
            bounds.lower()[column]
        });
        control.cancel();
        Ok(samples)
    };
    let control = JobControl::new(30.0).unwrap();
    assert!(matches!(
        compute_projections_with_sampler(&domain, &mut model, &mut cancel_sampler, 0, &control),
        Err(XRayError::Cancelled)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(control.progress().unwrap().sampling.calls, 1);
    assert_eq!(control.progress().unwrap().sampling.prediction_work, None);
    let mut observed = domain.clone();
    observed
        .set_evaluator_input_provider(Some(Arc::new(|| {
            std::thread::sleep(std::time::Duration::from_millis(15));
            InputSnapshot::new("slow-observer-v1", json!({}), true)
        })))
        .unwrap();
    assert!(matches!(
        compute_projections(&observed, &mut model, 0, &JobControl::new(0.001).unwrap()),
        Err(XRayError::DeadlineExceeded)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// The native Latin policy exposes midpoint options and retains a fixed hidden coordinate without predictor work.
#[test]
fn configured_latin_sampling_uses_every_stratum_and_reports_no_predictor_calls() {
    let mut domain = projection_domain();
    let mut config = domain.config().clone();
    config.variables[2].box_lower = 3.0;
    config.variables[2].box_upper = 3.0;
    config.projection_sampling = ProjectionSampling {
        id: "latin-hypercube".into(),
        version: "1".into(),
        options: json!({"scramble":false}),
    };
    domain.replace_config(config).unwrap();
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| response(samples, -1.0);
    let result =
        compute_projections(&domain, &mut model, 5, &JobControl::new(30.0).unwrap()).unwrap();
    let mut x = result.projections[0].arrays().samples.column(0).to_vec();
    x.sort_by(f64::total_cmp);
    assert_eq!(
        x,
        (0..8)
            .map(|index| 10.0 * (index as f64 + 0.5) / 8.0)
            .collect::<Vec<_>>()
    );
    assert!(
        result.projections[0]
            .arrays()
            .samples
            .column(2)
            .iter()
            .all(|&value| value == 3.0)
    );
    assert_eq!(
        result.sampling.prediction_work,
        Some(PredictionWork::default())
    );
}

/// Color and label changes preserve accepted numerical evidence and selection; quantity and resource-limit changes invalidate it.
#[test]
fn display_only_edits_recolor_exports_without_any_new_model_work() {
    let mut domain = projection_domain();
    let mut config = domain.config().clone();
    config.samples_per_pair = 32;
    domain.replace_config(config).unwrap();
    let calls = AtomicUsize::new(0);
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        calls.fetch_add(samples.nrows(), Ordering::SeqCst);
        Ok(XRayEvaluation::deficits(DesignEvaluation::new(
            Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| samples[(row, 0)] - 5.0),
            Array2::zeros((samples.nrows(), 0)),
        )?))
    };
    let optimization =
        compute_optimization(&domain, &mut model, 3, &JobControl::new(30.0).unwrap()).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_optimization(optimization).unwrap();
    let projections = compute_projections(
        &session.domain,
        &mut model,
        4,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    assert!(
        projections.projections[0]
            .arrays()
            .violated_requirement
            .iter()
            .any(Option::is_some)
    );
    let selected = projections.projections[0].sample_row(0).to_vec();
    session.commit_projections(projections).unwrap();
    session.select_nearest(0, selected[0], selected[1]).unwrap();
    let before_svg = session.projection_svg(0, 900, 600).unwrap().svg;
    let before_revision = session.domain.revision();
    let before_rows = calls.load(Ordering::SeqCst);
    let producing = session
        .projection_result()
        .unwrap()
        .producing_configuration
        .clone();
    let mut config = session.domain.config().clone();
    config.quantities[0].violation_color = [1, 2, 3];
    session.domain.replace_config(config).unwrap();
    assert!(session.projections_current());
    assert!(session.optimization_current());
    assert_eq!(session.domain.revision(), before_revision);
    assert_ne!(session.projection_svg(0, 900, 600).unwrap().svg, before_svg);
    assert!(session.selected().is_some());
    let mut config = session.domain.config().clone();
    config.variables[0].display_name = "Current X".into();
    config.monitor = 2;
    config.maximum_number_of_plots_per_row = 1;
    session.domain.replace_config(config).unwrap();
    assert!(
        session
            .projection_svg(0, 900, 600)
            .unwrap()
            .svg
            .contains("Current X")
    );
    session.results_csv().unwrap();
    let bytes = session.session_json().unwrap();
    let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        record["configuration"]["quantities"][0]["violation_color"],
        json!([1, 2, 3])
    );
    assert_eq!(
        session
            .projection_result()
            .unwrap()
            .producing_configuration
            .configuration,
        producing.configuration
    );
    let restored =
        XRaySession::from_session_json(&bytes, &Default::default(), &Default::default()).unwrap();
    assert!(restored.projections_current());
    assert!(restored.optimization_current());
    assert_eq!(calls.load(Ordering::SeqCst), before_rows);
    let accepted_domain = session.domain.clone();
    let mut numerical = session.domain.config().clone();
    numerical.quantities[0].upper = 1.0;
    session.domain.replace_config(numerical).unwrap();
    assert!(!session.projections_current());
    assert!(!session.optimization_current());
    assert!(session.results_csv().is_err());
    session.domain = accepted_domain;
    let mut limits = session.domain.config().clone();
    limits.limits.maximum_wall_time_seconds += 1.0;
    session.domain.replace_config(limits).unwrap();
    assert!(session.projections_current());
    assert!(session.optimization_current());
}

/// Return a live observer that declares the response offset and excludes every runtime counter.
fn offset_provider(offset: Arc<AtomicU64>) -> InputProvider {
    Arc::new(move || {
        InputSnapshot::new(
            "offset-v1",
            json!({"offset":f64::from_bits(offset.load(Ordering::SeqCst))}),
            true,
        )
    })
}

/// Runtime work stays current, but coefficient mutation rejects completed commits and current exports without a domain assignment.
#[test]
fn declared_offset_changes_stale_evidence_while_runtime_counters_keep_it_current() {
    let offset = Arc::new(AtomicU64::new((-1.0_f64).to_bits()));
    let calls = AtomicUsize::new(0);
    let cache = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let mut domain = projection_domain();
    domain
        .set_evaluator_input_provider(Some(offset_provider(offset.clone())))
        .unwrap();
    let mut model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        calls.fetch_add(samples.nrows(), Ordering::SeqCst);
        cache.borrow_mut().push(samples[(0, 0)]);
        response(samples, f64::from_bits(offset.load(Ordering::SeqCst)))
    };
    let mut session = XRaySession::new(domain);
    let missing = session.projections_configuration_status().unwrap();
    assert!(!missing.producing_inputs_available);
    assert!(!missing.results_are_stale);
    let result = compute_projections(
        &session.domain,
        &mut model,
        1,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    assert!(!cache.borrow().is_empty());
    cache.borrow_mut().clear();
    calls.fetch_add(10, Ordering::SeqCst);
    session.commit_projections(result.clone()).unwrap();
    let current = session.projections_configuration_status().unwrap();
    assert!(current.inputs_match);
    assert!(current.provenance_verifiable);
    let revision = session.domain.revision();
    offset.store(2.0_f64.to_bits(), Ordering::SeqCst);
    assert_eq!(session.domain.revision(), revision);
    assert!(matches!(
        session.commit_projections(result),
        Err(XRayError::StaleResult)
    ));
    assert!(
        session
            .projections_configuration_status()
            .unwrap()
            .inputs_changed
    );
    assert!(session.results_csv().is_err());
    let mut editing_model = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        let result = response(samples, 2.0);
        offset.store(3.0_f64.to_bits(), Ordering::SeqCst);
        result
    };
    assert!(matches!(
        compute_projections(
            &session.domain,
            &mut editing_model,
            1,
            &JobControl::new(30.0).unwrap()
        ),
        Err(XRayError::StaleResult)
    ));
    offset.store((-0.0_f64).to_bits(), Ordering::SeqCst);
    let mut reciprocal = |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
        response(samples, 1.0 / f64::from_bits(offset.load(Ordering::SeqCst)))
    };
    let signed = compute_projections(
        &session.domain,
        &mut reciprocal,
        0,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    offset.store(0.0_f64.to_bits(), Ordering::SeqCst);
    assert!(matches!(
        session.commit_projections(signed),
        Err(XRayError::StaleResult)
    ));
}

/// Input-aware factories preserve copied responses; portable restoration remains unverifiable until a live declaration is attached.
#[test]
fn declared_factory_clones_coefficients_and_restoration_does_not_restore_a_live_model() {
    let offset = Arc::new(AtomicU64::new((-1.0_f64).to_bits()));
    let mut registry = EvaluatorRegistry::default();
    registry
        .register_with_inputs(
            "test.model",
            "1",
            offset_provider(offset.clone()),
            Arc::new(|snapshot| {
                let frozen = snapshot.inputs["offset"].as_f64().unwrap();
                Ok(Box::new(
                    move |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
                        response(samples, frozen)
                    },
                ))
            }),
        )
        .unwrap();
    let mut domain = projection_domain();
    registry.bind_domain(&mut domain).unwrap();
    let frozen = domain.snapshot().unwrap();
    offset.store(3.0_f64.to_bits(), Ordering::SeqCst);
    let mut model = registry.create_for_domain(&frozen).unwrap();
    let result =
        compute_projections(&frozen, model.as_mut(), 0, &JobControl::new(30.0).unwrap()).unwrap();
    assert!(
        result.projections[0]
            .arrays()
            .performance_deficit
            .iter()
            .all(|&value| value == -1.0)
    );
    let mut live_session = XRaySession::new(domain);
    assert!(matches!(
        live_session.commit_projections(result),
        Err(XRayError::StaleResult)
    ));
    let current = compute_projections(
        &live_session.domain,
        &mut *registry.create_for_domain(&live_session.domain).unwrap(),
        0,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    live_session.commit_projections(current).unwrap();
    let bytes = live_session.session_json().unwrap();
    let mut restored =
        XRaySession::from_session_json(&bytes, &Default::default(), &Default::default()).unwrap();
    assert!(restored.projections_current());
    assert!(
        !restored
            .projections_configuration_status()
            .unwrap()
            .provenance_verifiable
    );
    registry.bind_domain(&mut restored.domain).unwrap();
    assert!(
        restored
            .projections_configuration_status()
            .unwrap()
            .provenance_verifiable
    );
    let mut changed_limits = restored.domain.config().limits.clone();
    changed_limits.maximum_wall_time_seconds += 1.0;
    // A different deadline changes no number, so the restored evidence stays current.
    let relimited =
        XRaySession::from_session_json(&bytes, &changed_limits, &Default::default()).unwrap();
    assert!(relimited.projections_current());
    assert!(relimited.session_json().is_ok());
    let mut unknown = XRaySession::new(projection_domain());
    let result = compute_projections(
        &unknown.domain,
        &mut |samples: ArrayView2<'_, f64>, _config: &XRayConfig| response(samples, -1.0),
        0,
        &JobControl::new(30.0).unwrap(),
    )
    .unwrap();
    unknown.commit_projections(result).unwrap();
    assert!(unknown.projections_current());
    assert!(
        !unknown
            .projections_configuration_status()
            .unwrap()
            .provenance_verifiable
    );
}

/// Worker models and sampler factories use their captured inputs, and a later live edit rejects their completed result.
#[test]
fn registered_worker_freezes_declared_sampler_and_model_inputs_before_background_work() {
    let offset = Arc::new(AtomicU64::new((-1.0_f64).to_bits()));
    let fraction = Arc::new(AtomicU64::new(0.25_f64.to_bits()));
    let mut registry = EvaluatorRegistry::default();
    registry
        .register_with_inputs(
            "test.model",
            "1",
            offset_provider(offset.clone()),
            Arc::new(|inputs| {
                let value = inputs.inputs["offset"].as_f64().unwrap();
                Ok(Box::new(
                    move |samples: ArrayView2<'_, f64>, _config: &XRayConfig| {
                        response(samples, value)
                    },
                ))
            }),
        )
        .unwrap();
    let observed_fraction = fraction.clone();
    let sampler_inputs: InputProvider = Arc::new(move || {
        InputSnapshot::new(
            "sampler-v1",
            json!({"fraction": f64::from_bits(observed_fraction.load(Ordering::SeqCst))}),
            true,
        )
    });
    registry
        .samplers
        .register_with_inputs(
            "declared-quarter",
            "1",
            sampler_inputs,
            Arc::new(|_configuration, inputs| {
                let fraction = inputs.inputs["fraction"].as_f64().unwrap();
                Ok(Box::new(
                    move |bounds: &DesignBox,
                          count: usize,
                          _rng: &mut dyn RngCore,
                          _options: &ProjectionSampling,
                          control: &JobControl| {
                        control.check()?;
                        Ok(Array2::from_shape_fn(
                            (count, bounds.dimension()),
                            |(_, column)| {
                                bounds.lower()[column] * (1.0 - fraction)
                                    + bounds.upper()[column] * fraction
                            },
                        ))
                    },
                ))
            }),
        )
        .unwrap();
    let mut domain = projection_domain();
    let mut config = domain.config().clone();
    config.projection_sampling = ProjectionSampling {
        id: "declared-quarter".into(),
        version: "1".into(),
        options: json!({}),
    };
    domain.replace_config(config).unwrap();
    registry.bind_domain(&mut domain).unwrap();
    let mut worker = designopt_xray::XRayWorker::default();
    worker
        .start(designopt_xray::JobKind::Projections, &domain, &registry, 6)
        .unwrap();
    offset.store(2.0_f64.to_bits(), Ordering::SeqCst);
    fraction.store(0.75_f64.to_bits(), Ordering::SeqCst);
    let started = std::time::Instant::now();
    let completed = loop {
        if let Some(result) = worker.poll() {
            break result.unwrap();
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "registered worker did not return its small computation"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    let designopt_xray::JobResult::Projections(result) = completed else {
        panic!("worker returned the wrong operation");
    };
    for row in result.projections[0].arrays().samples.rows() {
        assert_eq!(row.to_vec(), vec![2.5, -0.5, 3.0]);
    }
    assert!(
        result.projections[0]
            .arrays()
            .performance_deficit
            .iter()
            .all(|&value| value == -1.0)
    );
    assert!(!worker.is_busy());
    assert!(matches!(
        XRaySession::new(domain).commit_projections(*result),
        Err(XRayError::StaleResult)
    ));
}
