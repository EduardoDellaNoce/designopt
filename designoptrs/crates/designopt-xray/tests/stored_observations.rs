//! Protect stored-source row provenance, data-only projections, and observed-only trimming.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_io::workbook::CellValue;
use designopt_sso::{
    BoxMeasure, BoxTrimmer, TrimOptions, TrimResult, TrimmingPasses, box_measure_volume,
};
use designopt_xray::{
    DesignVariable, EvaluatorRegistry, JobControl, JobKind, JobResult, PanelRows,
    QuantityOfInterest, StoredTrimCallbacks, XRayConfig, XRayDomain, XRayError, XRayResourceLimits,
    XRaySampleData, XRaySession, XRaySourceMode, XRayWorker, compute_projections,
    compute_stored_projections, compute_stored_trim, stored_evaluation, trim_stored_box,
    trim_stored_box_with,
};
use ndarray::{Array2, ArrayView1, ArrayView2, array};

/// Build an explicit three-coordinate stored domain with unit upper performance and zero physical limits.
fn stored_domain(
    points: &Array2<f64>,
    performance: &Array2<f64>,
    physical: &Array2<f64>,
) -> XRayDomain {
    let variables = ["a", "b", "c"]
        .into_iter()
        .map(|name| DesignVariable::new(name, -1.0, 1.0, -0.2, 0.2).unwrap())
        .collect();
    let mut config = XRayConfig::new(
        variables,
        vec![QuantityOfInterest::new("response", f64::NEG_INFINITY, 1.0).unwrap()],
        "unused-model",
    )
    .unwrap();
    config
        .physical_quantities
        .push(QuantityOfInterest::new("physical", f64::NEG_INFINITY, 0.0).unwrap());
    let data = XRaySampleData::new(
        points.view(),
        performance.view(),
        Some(physical.view()),
        vec![],
        vec![],
    )
    .unwrap();
    XRayDomain::from_samples(config, data).unwrap()
}

/// Stored columns follow their names after record reordering, and construction owns an independent observation copy.
/// This prevents caller mutation or reordered configuration records from changing a response's numerical meaning.
#[test]
fn names_keep_stored_columns_aligned_after_record_reordering() {
    let mut points = array![[0.5, 0.1, 0.0], [0.6, 0.2, 0.0]];
    let performance = array![[0.5], [f64::INFINITY]];
    let physical = array![[-1.0], [-1.0]];
    let mut domain = stored_domain(&points, &performance, &physical);
    points[(0, 0)] = -0.8;
    assert_eq!(
        domain
            .config()
            .sample_data
            .as_ref()
            .unwrap()
            .design_samples()[(0, 0)],
        0.5
    );
    let mut configuration = domain.config().clone();
    configuration.variables.swap(0, 1);
    domain.replace_config(configuration).unwrap();
    assert_eq!(
        domain
            .config()
            .sample_data
            .as_ref()
            .unwrap()
            .variable_names(),
        &["b", "a", "c"]
    );
    assert_eq!(
        domain
            .config()
            .sample_data
            .as_ref()
            .unwrap()
            .design_samples()
            .row(0),
        array![0.1, 0.5, 0.0]
    );
    assert_eq!(
        stored_evaluation(&domain)
            .unwrap()
            .evaluation
            .performance_deficit()[(1, 0)],
        f64::INFINITY
    );
    let mut model_source = domain.config().clone();
    model_source.sample_data = None;
    model_source.evaluator_id = "model".into();
    assert!(domain.replace_config(model_source).is_err());
    assert!(
        domain
            .set_evaluator_input_provider(Some(std::sync::Arc::new(|| {
                Err(XRayError::InvalidInput(
                    "must not observe a model in stored mode".into(),
                ))
            })))
            .is_err()
    );
    assert!(
        XRaySampleData::new(
            array![[0.0, 0.0]].view(),
            array![[f64::NAN]].view(),
            None,
            vec![],
            vec![]
        )
        .is_err()
    );
}

/// With stored observations, a display edit keeps the projections current, a bound edit makes them
/// historical, and each stamp holds the texts of the installed configuration.
/// This protects the comparison that skips shared stored observations: a wrong comparison would make
/// samples historical after a display edit, keep them current after a bound edit, or stamp the texts
/// of an earlier configuration.
#[test]
fn stored_edits_keep_freshness_and_stamp_texts_exact() {
    let points = array![[0.5, 0.0, 0.0], [0.1, 0.1, 0.1]];
    let performance = array![[0.1], [2.0]];
    let physical = array![[-1.0], [-1.0]];
    let domain = stored_domain(&points, &performance, &physical);
    let control = JobControl::new(30.0).unwrap();
    let result = compute_stored_projections(&domain, 1, &control).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();

    let mut display = session.domain.config().clone();
    display.quantities[0].violation_color = [0, 0, 255];
    session.domain.replace_config(display).unwrap();
    assert!(session.projections_current());

    let mut bound = session.domain.config().clone();
    bound.variables[0].box_lower = -0.1;
    session.domain.replace_config(bound).unwrap();
    assert!(!session.projections_current());
    let stamp = session.domain.stamp().unwrap();
    assert_eq!(
        *stamp.configuration,
        session.domain.config().stamp_configuration().unwrap()
    );
    assert_eq!(
        *stamp.numerical_configuration,
        session.domain.config().numerical_configuration().unwrap()
    );
}

/// A stamp of stored observations holds their row and column counts and the SHA-256 digest of
/// their exact bits, not their values, in both texts. This protects the decided stamp contract:
/// a wrong byte layout, a lost sign of zero, or values written into the stamp would fail here.
/// The expected digests were computed independently with Python `hashlib` from the documented
/// message: four little-endian 64-bit counts, then the bit patterns of the values in row-major order.
#[test]
fn stored_stamps_hold_the_observation_digest_instead_of_values() {
    let performance = array![[0.1], [f64::INFINITY]];
    let physical = array![[-1.0], [-1.0]];
    let negative_zero = stored_domain(
        &array![[0.5, -0.0, 0.0], [0.1, 0.1, 0.1]],
        &performance,
        &physical,
    );
    let positive_zero = stored_domain(
        &array![[0.5, 0.0, 0.0], [0.1, 0.1, 0.1]],
        &performance,
        &physical,
    );
    let record = |digest: &str| {
        serde_json::json!({
            "rows": 2,
            "design_columns": 3,
            "performance_columns": 1,
            "physical_columns": 1,
            "sha256": digest,
        })
    };
    let stamp = negative_zero.stamp().unwrap();
    for text in [&stamp.configuration, &stamp.numerical_configuration] {
        let value: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            value["sample_data"],
            record("efde904b20a1312c3ed700087aaeaf213907d53c666d5c994b0b24c6bd16ba41")
        );
    }
    let other: serde_json::Value =
        serde_json::from_str(&positive_zero.stamp().unwrap().numerical_configuration).unwrap();
    assert_eq!(
        other["sample_data"],
        record("72bf1be0b1cb8bbb926190fe220a9e5ac6992f19437633b2f6bf2ec626134ef1")
    );
    // The complete configuration of a session still holds every stored value.
    let full: serde_json::Value =
        serde_json::to_value(negative_zero.config()).unwrap()["sample_data"].clone();
    assert_eq!(full["design_samples"]["rows"], 2);
}

/// Stored panels hold only source row indices into one shared evaluation, and a saved session
/// writes the stored observations and their labels once, whatever the number of panels. The
/// restored panels read the same rows and labels. This protects the single copy of the stored
/// rows in memory and in the session file.
#[test]
fn stored_panels_share_one_evaluation_and_sessions_write_the_rows_once() {
    let points = array![
        [0.1, 0.0, 0.0],
        [0.6, 0.1, 0.0],
        [0.0, 0.7, 0.1],
        [0.1, 0.1, -0.5]
    ];
    let performance = array![[0.1], [2.0], [0.3], [f64::INFINITY]];
    let physical = array![[-1.0], [-1.0], [1.0], [-1.0]];
    let domain = stored_domain(&points, &performance, &physical);
    let result = compute_stored_projections(&domain, 7, &JobControl::new(30.0).unwrap()).unwrap();
    let sources: Vec<_> = result
        .projections
        .iter()
        .map(|projection| match &projection.rows {
            PanelRows::Stored(rows) => std::sync::Arc::clone(&rows.source),
            PanelRows::Sampled(_) => panic!("a stored projection holds source indices"),
        })
        .collect();
    assert!(
        sources
            .iter()
            .all(|source| std::sync::Arc::ptr_eq(source, &sources[0]))
    );
    let mut session = XRaySession::new(domain);
    session.commit_projections(result.clone()).unwrap();
    let text = String::from_utf8(session.session_json().unwrap()).unwrap();
    assert_eq!(text.matches("\"design_samples\"").count(), 1);
    assert_eq!(text.matches("\"stored_evaluation\"").count(), 1);
    let restored = XRaySession::from_session_json(
        text.as_bytes(),
        &XRayResourceLimits::default(),
        &Default::default(),
    )
    .unwrap();
    assert!(restored.projections_current());
    for (old, new) in result
        .projections
        .iter()
        .zip(&restored.projection_result().unwrap().projections)
    {
        assert_eq!(old.source_indices(), new.source_indices());
        for row in 0..old.len() {
            assert_eq!(old.sample_row(row), new.sample_row(row));
            assert_eq!(
                old.performance_deficit_row(row),
                new.performance_deficit_row(row)
            );
            assert_eq!(old.row_labels(row), new.row_labels(row));
        }
    }
}

/// Each panel retains only eligible source rows, including duplicates, without sampler or evaluator work.
/// Empty panels remain valid, and portable sessions preserve exact row provenance and raw measure rejection.
#[test]
fn stored_projections_keep_variable_panel_counts_and_zero_model_work() {
    let points = array![
        [0.5, 0.0, 0.0],
        [0.6, 0.7, 0.0],
        [0.7, 0.0, 0.8],
        [2.0, 0.0, 0.0],
        [0.5, 0.0, 0.0]
    ];
    let performance = array![[0.1], [2.0], [0.3], [0.0], [f64::INFINITY]];
    let physical = array![[-1.0], [-1.0], [1.0], [-1.0], [-1.0]];
    let mut domain = stored_domain(&points, &performance, &physical);
    let mut configuration = domain.config().clone();
    configuration.samples_per_pair = 2_000_001;
    domain.replace_config(configuration).unwrap();
    let plan = domain.config().plan_workload().unwrap();
    assert_eq!(plan.source_mode, XRaySourceMode::Stored);
    assert_eq!(plan.per_pair_counts, vec![3, 3, 0]);
    assert_eq!(
        (
            plan.sample_count,
            plan.evaluation_count,
            plan.samples_per_pair
        ),
        (6, 0, 0)
    );
    let mut forbidden = |_samples: ArrayView2<'_, f64>,
                         _configuration: &XRayConfig|
     -> designopt_xray::Result<designopt_xray::XRayEvaluation> {
        panic!("stored sources must not evaluate a model")
    };
    let control = JobControl::new(30.0).unwrap();
    let result = compute_projections(&domain, &mut forbidden, 7, &control).unwrap();
    assert_eq!(result.projections[0].source_indices(), Some(&[0, 1, 4][..]));
    assert_eq!(result.projections[1].source_indices(), Some(&[0, 2, 4][..]));
    assert_eq!(result.projections[2].arrays().samples.dim(), (0, 3));
    assert_eq!(result.evaluation_batches, 0);
    assert_eq!(result.sampling.calls, 0);
    assert_eq!(result.sampling.returned_rows, 0);
    assert_eq!(control.progress().unwrap().evaluated_rows, 0);
    assert_eq!(control.progress().unwrap().completed_pairs, 3);
    assert!(result.projections[0].row_labels(2).model_rejected);
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    assert!(
        session
            .projections_configuration_status()
            .unwrap()
            .provenance_verifiable
    );
    let encoded = session.session_json().unwrap();
    let mut restored = XRaySession::from_session_json(
        &encoded,
        &XRayResourceLimits::default(),
        &Default::default(),
    )
    .unwrap();
    assert!(restored.projections_current());
    assert_eq!(
        restored.projection_result().unwrap().projections[0].source_indices(),
        Some(&[0, 1, 4][..])
    );
    assert!(restored.projection_svg(2, 500, 400).is_ok());
    assert!(restored.select_nearest(2, 0.0, 0.0).is_err());
    // A panel that lists another row, and a shared evaluation with another label, are rejected.
    let mut tampered =
        compute_stored_projections(&restored.domain, 7, &JobControl::new(30.0).unwrap()).unwrap();
    let PanelRows::Stored(rows) = &mut tampered.projections[0].rows else {
        panic!("a stored projection holds source indices");
    };
    std::sync::Arc::make_mut(&mut rows.source_indices)[0] = 3;
    assert!(restored.commit_projections(tampered).is_err());
    let mut tampered =
        compute_stored_projections(&restored.domain, 7, &JobControl::new(30.0).unwrap()).unwrap();
    let mut evaluation = tampered.stored_evaluation().unwrap().clone();
    evaluation.is_good_performance[0] = !evaluation.is_good_performance[0];
    let evaluation = std::sync::Arc::new(evaluation);
    for projection in &mut tampered.projections {
        if let PanelRows::Stored(rows) = &mut projection.rows {
            rows.source = std::sync::Arc::clone(&evaluation);
        }
    }
    assert!(restored.commit_projections(tampered).is_err());
    let mut worker = designopt_xray::XRayWorker::default();
    worker
        .start(
            designopt_xray::JobKind::Projections,
            &restored.domain,
            &EvaluatorRegistry::default(),
            7,
        )
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while worker.is_busy() {
        if let Some(result) = worker.poll() {
            assert!(result.is_ok());
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "stored projection worker did not finish"
        );
        std::thread::yield_now();
    }
}

/// Stored trimming protects only jointly valid observed rows, even when a looser intermediate requirement space is selected.
/// The result remains inside their extent and reports actual retained observations and capped search evidence.
#[test]
fn observed_only_box_trimming_preserves_validity_and_reports_actual_rows() {
    let points = array![
        [0.0, 0.0, 0.0],
        [0.4, 0.4, 0.4],
        [1.0, 1.0, 1.0],
        [0.7, 0.7, 0.7]
    ];
    let performance = array![[0.0], [2.0], [0.0], [0.0]];
    let physical = array![[-1.0], [-1.0], [-1.0], [1.0]];
    let mut domain = stored_domain(&points, &performance, &physical);
    let mut config = domain.config().clone();
    config.requirement_space = designopt_sso::RequirementSpace::Omega0;
    domain.replace_config(config).unwrap();
    let before = domain.stamp().unwrap();
    let result = trim_stored_box(&domain, None, 0).unwrap();
    assert_eq!(result.number_stored_rows, 4);
    assert_eq!(result.total_valid_rows, 2);
    assert_eq!(result.initial_box.lower(), &array![0.0, 0.0, 0.0]);
    assert_eq!(result.initial_box.upper(), &array![1.0, 1.0, 1.0]);
    assert!(result.number_valid_rows > 0);
    assert_eq!(result.number_other_rows, 0);
    assert!(result.trimming_complete);
    assert_eq!(result.options.trimming.maximum_passes, Some(200));
    assert_eq!(
        result.options.trimming.passes,
        designopt_sso::TrimmingPasses::Reduced
    );
    assert!(result.final_measure.is_finite() && result.final_measure >= 0.0);
    assert!(
        result
            .candidate_box
            .lower()
            .iter()
            .zip(result.initial_box.lower())
            .all(|(a, b)| a >= b)
    );
    assert!(
        result
            .candidate_box
            .upper()
            .iter()
            .zip(result.initial_box.upper())
            .all(|(a, b)| a <= b)
    );
    assert_eq!(domain.stamp().unwrap(), before);
}

/// Shared stored-workbook columns use exact names and preserve physical responses across a native round trip.
/// This prevents normalized headers from binding a stored value to a different variable or requirement.
#[test]
fn stored_workbook_roundtrip_preserves_named_observations() {
    let points = array![[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]];
    let performance = array![[0.0], [f64::INFINITY]];
    let physical = array![[-1.0], [1.0]];
    let domain = stored_domain(&points, &performance, &physical);
    let workbook = designopt_xray::workbook::configuration_workbook(domain.config()).unwrap();
    let config = designopt_xray::workbook::configuration_from_workbook(
        &workbook,
        "",
        "",
        &XRayResourceLimits::default(),
    )
    .unwrap();
    assert_eq!(config.source_mode(), XRaySourceMode::Stored);
    assert_eq!(config.sample_data, domain.config().sample_data);
    assert!(
        designopt_xray::workbook::configuration_from_workbook(
            &workbook,
            "model",
            "1",
            &XRayResourceLimits::default()
        )
        .is_err()
    );
    let mut replaced = workbook;
    replaced
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Stored Samples")
        .unwrap()
        .rows[1][0] = designopt_io::workbook::CellValue::Error("unused replacement row".into());
    let option = replaced
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    option.rows.last_mut().unwrap()[1] = designopt_io::workbook::CellValue::Text("{broken".into());
    let config = designopt_xray::workbook::configuration_from_workbook_with_samples(
        &replaced,
        "",
        "",
        &XRayResourceLimits::default(),
        domain.config().sample_data.clone(),
    )
    .unwrap();
    assert_eq!(config.sample_data, domain.config().sample_data);
}

/// A response of positive infinity rejects its row, also for a quantity that has only a lower limit.
/// This protects against a rejected row that looks good and counts as valid when its upper side is inactive.
#[test]
fn positive_infinity_rejects_a_row_in_a_column_without_an_upper_limit() {
    let variables = ["a", "b"]
        .into_iter()
        .map(|name| DesignVariable::new(name, 0.0, 1.0, 0.0, 1.0).unwrap())
        .collect();
    let quantities = vec![QuantityOfInterest::new("gain", 1.0, f64::INFINITY).unwrap()];
    let config = XRayConfig::new(variables, quantities, "unused-model").unwrap();
    let data = XRaySampleData::new(
        array![[0.2, 0.2], [0.6, 0.6]].view(),
        array![[2.0], [f64::INFINITY]].view(),
        None,
        vec![],
        vec![],
    )
    .unwrap();
    let domain = XRayDomain::from_samples(config, data).unwrap();
    let deficit = stored_evaluation(&domain).unwrap().evaluation;
    assert!(deficit.performance_deficit()[(0, 0)] <= 0.0);
    assert_eq!(deficit.performance_deficit()[(1, 0)], f64::INFINITY);
    let projections =
        compute_stored_projections(&domain, 0, &JobControl::new(30.0).unwrap()).unwrap();
    let panel = projections.projections[0].arrays();
    assert_eq!(*panel.model_rejected, vec![false, true]);
    assert_eq!(*panel.is_good_performance, vec![true, false]);
    let trimmed = trim_stored_box(&domain, None, 0).unwrap();
    assert_eq!(trimmed.total_valid_rows, 1);
}

/// Trimming uses the options of the configuration when they exist, and the reduced defaults when they do not.
/// This protects against a parsed pass cap that stored trimming ignores.
#[test]
fn stored_trimming_uses_the_configured_optimization_options() {
    let points = array![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let performance = array![[0.0], [0.0]];
    let physical = array![[-1.0], [-1.0]];
    let mut domain = stored_domain(&points, &performance, &physical);
    let default = trim_stored_box(&domain, None, 0).unwrap();
    assert_eq!(default.options.trimming.maximum_passes, Some(200));
    // Every row in the extent is valid, so the zero pass count is the true count.
    assert_eq!(default.trimming_passes, 0);
    assert!(default.trimming_complete);
    let mut config = domain.config().clone();
    let mut options = config.effective_optimization_options();
    options.trimming.maximum_passes = Some(3);
    config.optimization_options = Some(options);
    domain.replace_config(config).unwrap();
    let configured = trim_stored_box(&domain, None, 0).unwrap();
    assert_eq!(configured.options.trimming.maximum_passes, Some(3));
}

/// An optimization job on stored rows trims them without a model, and its commit installs the candidate box.
/// A partial workbook record keeps reduced passes and the 200-pass cap for its unset keys.
/// This protects against a disabled Optimize command, and against one set key changing the pass policy.
#[test]
fn optimization_job_trims_stored_rows_and_partial_options_keep_the_stored_defaults() {
    let points = array![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]];
    let performance = array![[0.0], [2.0], [0.0]];
    let physical = array![[-1.0], [-1.0], [-1.0]];
    let domain = stored_domain(&points, &performance, &physical);
    let expected = trim_stored_box(&domain, None, 0).unwrap();
    assert!(expected.trimming_passes > 0);
    let mut session = XRaySession::new(domain.clone());
    let mut worker = XRayWorker::default();
    worker
        .start(
            JobKind::Optimization,
            &domain,
            &EvaluatorRegistry::default(),
            0,
        )
        .unwrap();
    let result = loop {
        if let Some(answer) = worker.poll() {
            break answer.unwrap();
        }
        std::thread::yield_now();
    };
    let JobResult::StoredTrim(trim) = result else {
        panic!("a stored optimization job returns a stored trim");
    };
    assert_eq!(trim.result.candidate_box, expected.candidate_box);
    session.commit_stored_trim(*trim).unwrap();
    assert_eq!(
        session.domain.config().solution_box().unwrap(),
        expected.candidate_box
    );

    let mut workbook = designopt_xray::workbook::configuration_workbook(domain.config()).unwrap();
    let options = workbook
        .sheets
        .iter_mut()
        .find(|sheet| sheet.name == "Other Options")
        .unwrap();
    options.rows.push(vec![
        CellValue::Text("optimization_options".into()),
        CellValue::Text("{'trimming_slack',0.25}".into()),
    ]);
    workbook
        .sheets
        .retain(|sheet| sheet.name != "Native Configuration");
    let read = |workbook: &designopt_io::workbook::WorkbookData| {
        designopt_xray::workbook::configuration_from_workbook(
            workbook,
            "",
            "",
            &XRayResourceLimits::default(),
        )
    };
    let config = read(&workbook).unwrap();
    let trimming = config.optimization_options.unwrap().trimming;
    assert_eq!(trimming.slack, 0.25);
    assert_eq!(trimming.passes, TrimmingPasses::Reduced);
    assert_eq!(trimming.maximum_passes, Some(200));
    // The keys are box batch-table columns. A JSON object of Rust fields, a Rust field name, and
    // an enumerated value that names no choice fail; enumerated values follow the choice-name rule, so
    // `omega 1` keeps its space. This protects against a JSON-only reader that DesignOptPy files fail in.
    for rejected in [
        r#"{"trimming": {"slack": 0.25}}"#,
        "{'trimming',1}",
        "{'requirement_space','omega 1'}",
    ] {
        let mut changed = workbook.clone();
        let options = changed
            .sheets
            .iter_mut()
            .find(|sheet| sheet.name == "Other Options")
            .unwrap();
        options.rows.last_mut().unwrap()[1] = CellValue::Text(rejected.into());
        let error = read(&changed).expect_err(rejected);
        assert!(
            error.to_string().contains("optimization_options"),
            "{rejected}: {error}"
        );
    }
}

/// A stored trim checks its job clock: a cancelled clock stops it with `Cancelled`, and a running
/// clock gives the box of `trim_stored_box`. This protects against a trim job that ignores Cancel
/// and the deadline, and so commits a box after the deadline.
#[test]
fn stored_trim_job_follows_its_job_clock() {
    let points = array![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]];
    let performance = array![[0.0], [2.0], [0.0]];
    let physical = array![[-1.0], [-1.0], [-1.0]];
    let domain = stored_domain(&points, &performance, &physical);
    let running = JobControl::new(30.0).unwrap();
    let trim = compute_stored_trim(&domain, 0, &running).unwrap();
    assert_eq!(
        trim.result.candidate_box,
        trim_stored_box(&domain, None, 0).unwrap().candidate_box
    );
    let cancelled = JobControl::new(30.0).unwrap();
    cancelled.cancel();
    assert!(matches!(
        compute_stored_trim(&domain, 0, &cancelled),
        Err(XRayError::Cancelled)
    ));
}

/// Protects the shared literal forms of `physical_feasibility_columns` in the reader and the writer.
/// Regression: the reader accepted only a JSON list and the writer wrote one, so a DesignOptPy workbook failed here.
#[test]
fn physical_feasibility_columns_use_the_literal_name_forms() {
    let variables = ["a", "b"]
        .into_iter()
        .map(|name| DesignVariable::new(name, -1.0, 1.0, -0.5, 0.5).unwrap())
        .collect();
    let mut config = XRayConfig::new(
        variables,
        vec![QuantityOfInterest::new("response", f64::NEG_INFINITY, 1.0).unwrap()],
        "unused-model",
    )
    .unwrap();
    for name in ["mass", "cost"] {
        config
            .physical_quantities
            .push(QuantityOfInterest::new(name, f64::NEG_INFINITY, 0.0).unwrap());
    }
    let data = XRaySampleData::new(
        array![[0.0, 0.0], [0.5, 0.5]].view(),
        array![[0.0], [2.0]].view(),
        Some(array![[-1.0, -1.0], [-1.0, 1.0]].view()),
        vec![],
        vec![],
    )
    .unwrap();
    let domain = XRayDomain::from_samples(config, data).unwrap();
    let workbook = designopt_xray::workbook::configuration_workbook(domain.config()).unwrap();
    let with_value = |value: &str| {
        let mut changed = workbook.clone();
        let options = changed
            .sheets
            .iter_mut()
            .find(|sheet| sheet.name == "Other Options")
            .unwrap();
        let row = options.rows.last_mut().unwrap();
        assert_eq!(
            row[0],
            CellValue::Text("physical_feasibility_columns".into())
        );
        assert_eq!(row[1], CellValue::Text("{'mass','cost'}".into()));
        row[1] = CellValue::Text(value.into());
        designopt_xray::workbook::configuration_from_workbook(
            &changed,
            "",
            "",
            &XRayResourceLimits::default(),
        )
    };
    let names = |value: &str| -> Vec<String> {
        with_value(value)
            .unwrap()
            .physical_quantities
            .iter()
            .map(|item| item.name.clone())
            .collect()
    };
    assert_eq!(names("{'mass';'cost'}"), ["mass", "cost"]);
    assert_eq!(names("'mass'"), ["mass"]);
    assert!(names("{}").is_empty());
    for rejected in [r#"["mass"]"#, "{'mass','mass'}"] {
        let error = with_value(rejected).expect_err(rejected);
        assert!(
            error.to_string().contains("physical_feasibility_columns"),
            "{rejected}: {error}"
        );
    }
}

/// A row can belong to several display layers. An infeasible row that also violates a requirement draws both marks.
/// A row with a physical response of positive infinity is infeasible and rejected, and it has no violation mark.
/// This protects against one color per row hiding a violation or a rejection behind the infeasible color.
#[test]
fn infeasible_rows_keep_their_violation_and_rejection_layers_in_the_svg() {
    let points = array![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
    let performance = array![[2.0], [2.0], [0.0]];
    let physical = array![[1.0], [-1.0], [f64::INFINITY]];
    let domain = stored_domain(&points, &performance, &physical);
    let result = compute_stored_projections(&domain, 0, &JobControl::new(30.0).unwrap()).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result).unwrap();
    let svg = session.projection_svg(0, 500, 400).unwrap().svg;
    let count = |color: &str| svg.matches(color).count();
    // Row 0 is infeasible and violated, row 1 is violated only, row 2 is infeasible and rejected.
    assert_eq!(count("#7d8796"), 2, "infeasible layer");
    assert_eq!(
        count("#ff0000"),
        2,
        "violated layer, default quantity color"
    );
    assert_eq!(count("#f5af37"), 1, "rejected layer");
}

/// Return a stored domain whose valid-row extent, the unit cube, holds two invalid rows: one bad and one physically
/// infeasible. So every stored trim of it has rows to exclude.
fn trim_fixture() -> XRayDomain {
    let points = array![
        [0.0, 0.0, 0.0],
        [0.4, 0.4, 0.4],
        [1.0, 1.0, 1.0],
        [0.7, 0.7, 0.7]
    ];
    let performance = array![[0.0], [2.0], [0.0], [0.0]];
    let physical = array![[-1.0], [-1.0], [-1.0], [1.0]];
    stored_domain(&points, &performance, &physical)
}

/// Return the result of a custom trimmer. Every trimmer result of these tests uses this one literal.
fn trim_result(candidate_box: DesignBox, measure: f64, passes_completed: usize) -> TrimResult {
    TrimResult {
        candidate_box,
        measure,
        passes_completed,
        search_complete: true,
        residual_exclusions: 0,
        residual_exclusion_indices: Vec::new(),
    }
}

/// A custom trimmer that ignores its inputs and returns a fixed box and pass count with the measure of that box.
struct FixedTrimmer {
    candidate: DesignBox,
    passes: usize,
}

impl BoxTrimmer for FixedTrimmer {
    /// Return the fixed box, its measure under `measure`, and the fixed pass count.
    fn trim(
        &mut self,
        _samples: ArrayView2<'_, f64>,
        _viable: ArrayView1<'_, bool>,
        _orders: &[Vec<usize>],
        _candidate: &DesignBox,
        _options: &TrimOptions,
        measure: &BoxMeasure<'_>,
    ) -> designopt_core::Result<TrimResult> {
        let value = measure(&self.candidate, Some(1.0))?;
        Ok(trim_result(self.candidate.clone(), value, self.passes))
    }
}

/// A custom measure equal to the built-in volume measure gives the box, the selected measure, the counts, and the
/// pass evidence of `trim_stored_box`. Fixture: `trim_fixture`, default options, seed 0.
/// Regression: the custom measure path changes the search.
#[test]
fn custom_volume_measure_reproduces_the_built_in_stored_trim() {
    let domain = trim_fixture();
    let expected = trim_stored_box(&domain, None, 0).unwrap();
    assert!(expected.trimming_passes > 0);
    let measure = |bounds: &DesignBox, fraction: Option<f64>| {
        box_measure_volume(bounds, fraction.unwrap_or(1.0))
    };
    let mut callbacks = StoredTrimCallbacks {
        measure: Some(&measure),
        ..Default::default()
    };
    let custom = trim_stored_box_with(&domain, None, 0, &mut callbacks).unwrap();
    assert_eq!(custom.candidate_box, expected.candidate_box);
    assert_eq!(custom.selected_measure, expected.selected_measure);
    assert_eq!(custom.final_measure, expected.final_measure);
    assert_eq!(
        [
            custom.total_valid_rows,
            custom.number_valid_rows,
            custom.number_other_rows,
            custom.trimming_passes
        ],
        [
            expected.total_valid_rows,
            expected.number_valid_rows,
            expected.number_other_rows,
            expected.trimming_passes
        ]
    );
    assert_eq!(custom.trimming_complete, expected.trimming_complete);
}

/// A custom ordering that reverses the rows is called, and the trimmed box stays inside the initial box with
/// consistent row counts. Fixture: `trim_fixture`, default options, seed 0.
/// Regression: the ordering is ignored.
#[test]
fn custom_ordering_is_called_and_keeps_the_box_contained() {
    let domain = trim_fixture();
    let calls = std::cell::Cell::new(0);
    let mut reverse = |scores: ArrayView1<'_, f64>| -> designopt_core::Result<Vec<Vec<usize>>> {
        calls.set(calls.get() + 1);
        Ok(vec![(0..scores.len()).rev().collect()])
    };
    let mut callbacks = StoredTrimCallbacks {
        ordering: Some(&mut reverse),
        ..Default::default()
    };
    let result = trim_stored_box_with(&domain, None, 0, &mut callbacks).unwrap();
    assert!(calls.get() >= 1);
    let (candidate, initial) = (&result.candidate_box, &result.initial_box);
    assert!(
        candidate
            .lower()
            .iter()
            .zip(initial.lower())
            .all(|(a, b)| a >= b)
    );
    assert!(
        candidate
            .upper()
            .iter()
            .zip(initial.upper())
            .all(|(a, b)| a <= b)
    );
    assert!(result.number_valid_rows <= result.total_valid_rows);
    assert!(result.number_valid_rows + result.number_other_rows <= result.number_stored_rows);
}

/// A custom trimmer that returns a box outside the initial box, or more passes than the pass cap, fails with the
/// shared messages. A result with both defects reports the pass cap first, in the order of DesignOptPy.
/// Fixture: `trim_fixture`, whose initial box is the unit cube, with the default cap of 200 passes.
/// Regression: an invalid custom result is reported as evidence.
#[test]
fn custom_trimmer_results_are_checked() {
    let domain = trim_fixture();
    let unit = DesignBox::new(array![0.0, 0.0, 0.0], array![1.0, 1.0, 1.0]).unwrap();
    let outside = DesignBox::new(array![-0.5, 0.0, 0.0], array![1.0, 1.0, 1.0]).unwrap();
    for (candidate, passes, message) in [
        (
            outside.clone(),
            1,
            "stored trimmer candidate must be contained within the valid-row extent",
        ),
        (
            unit.clone(),
            201,
            "capped trimmer must report passes_completed within the pass cap",
        ),
        (
            outside,
            201,
            "capped trimmer must report passes_completed within the pass cap",
        ),
    ] {
        let mut trimmer = FixedTrimmer { candidate, passes };
        let mut callbacks = StoredTrimCallbacks {
            trimmer: Some(&mut trimmer),
            ..Default::default()
        };
        let error = trim_stored_box_with(&domain, None, 0, &mut callbacks).unwrap_err();
        assert!(
            matches!(&error, XRayError::InvalidInput(text) if text == message),
            "{error}"
        );
    }
    let mut trimmer = FixedTrimmer {
        candidate: unit.clone(),
        passes: 3,
    };
    let mut callbacks = StoredTrimCallbacks {
        trimmer: Some(&mut trimmer),
        ..Default::default()
    };
    let accepted = trim_stored_box_with(&domain, None, 0, &mut callbacks).unwrap();
    assert_eq!(accepted.candidate_box, unit);
    assert_eq!(accepted.trimming_passes, 3);
}

/// Two trimming workers with a custom measure and the built-in trimmer fail before any trim work, and the measure
/// is never called. Fixture: `trim_fixture` with options that set two workers.
/// Regression: a non-thread-safe measure runs on worker threads.
#[test]
fn custom_measure_with_several_workers_fails_before_trimming() {
    let domain = trim_fixture();
    let mut options = domain.config().effective_optimization_options();
    options.trimming.workers = designopt_core::parallel::WorkerCount::new(2).unwrap();
    let calls = std::cell::Cell::new(0);
    let measure = |bounds: &DesignBox, fraction: Option<f64>| {
        calls.set(calls.get() + 1);
        box_measure_volume(bounds, fraction.unwrap_or(1.0))
    };
    let mut callbacks = StoredTrimCallbacks {
        measure: Some(&measure),
        ..Default::default()
    };
    let error = trim_stored_box_with(&domain, Some(&options), 0, &mut callbacks).unwrap_err();
    assert!(
        error.to_string().contains("needs the built-in measure"),
        "{error}"
    );
    assert_eq!(calls.get(), 0);
}

/// Read a reference vector of this crate as JSON.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode one number of a plan file: a JSON number or the tag `{"state": "nonfinite", "value": ...}`.
fn tagged_number(value: &serde_json::Value) -> f64 {
    match value["value"].as_str() {
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        Some("nan") => f64::NAN,
        _ => value.as_f64().unwrap(),
    }
}

/// Decode a matrix of tagged numbers, one JSON array per row.
fn tagged_matrix(value: &serde_json::Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(tagged_number).collect())
        .collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(r, c)| rows[r][c])
}

/// Decode a vector of tagged numbers.
fn tagged_vector(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(tagged_number)
        .collect()
}

/// The stored conversion with configured normalization factors and weights gives the DesignOptPy deficits of
/// `G047-stored-deficit-options.json`: a fixed factor and an automatic scale, side-specific upper and lower weights,
/// rows inside, on a limit, beyond each side, and with a `+inf` measure.
/// Fixture: the domain of the vector, two performance quantities (one upper-only) and one physical quantity.
/// Tolerance: relative 1e-12, absolute 1e-15 near zero; signed infinities compare exactly.
/// Regression: configured factors or weights are ignored or applied with another formula.
#[test]
fn stored_conversion_applies_factors_and_weights_like_python() {
    let vector = reference_vector("G047-stored-deficit-options.json");
    let variables = vector["variable_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| DesignVariable::new(name.as_str().unwrap(), 0.0, 1.0, 0.25, 0.75).unwrap())
        .collect();
    let lower = tagged_vector(&vector["quantity_lower"]);
    let upper = tagged_vector(&vector["quantity_upper"]);
    let quantities = vector["quantity_names"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(k, name)| {
            QuantityOfInterest::new(name.as_str().unwrap(), lower[k], upper[k]).unwrap()
        })
        .collect();
    let mut config = XRayConfig::new(variables, quantities, "unused").unwrap();
    config.physical_quantities = vec![
        QuantityOfInterest::new(
            "physical",
            tagged_vector(&vector["physical_lower"])[0],
            tagged_vector(&vector["physical_upper"])[0],
        )
        .unwrap(),
    ];
    config.performance_deficit_options =
        serde_json::from_value(vector["performance_deficit_options"].clone()).unwrap();
    config.physical_deficit_options =
        serde_json::from_value(vector["physical_deficit_options"].clone()).unwrap();
    let data = XRaySampleData::new(
        tagged_matrix(&vector["design_samples"]).view(),
        tagged_matrix(&vector["performance_measures"]).view(),
        Some(tagged_matrix(&vector["physical_measures"]).view()),
        vec![],
        vec![],
    )
    .unwrap();
    let domain = XRayDomain::from_samples(config, data).unwrap();
    let evaluation = stored_evaluation(&domain).unwrap().evaluation;
    for (actual, key) in [
        (evaluation.performance_deficit(), "performance_deficit"),
        (
            evaluation.physical_feasibility_deficit(),
            "physical_deficit",
        ),
    ] {
        let expected = tagged_matrix(&vector["expected"][key]);
        assert_eq!(actual.dim(), expected.dim(), "{key}");
        for (a, e) in actual.iter().zip(expected.iter()) {
            if e.is_infinite() {
                assert_eq!(a, e, "{key}");
            } else {
                assert!(
                    (a - e).abs() <= 1e-15 + 1e-12 * e.abs(),
                    "{key}: {a} != {e}"
                );
            }
        }
    }
}
