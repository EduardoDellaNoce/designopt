//! Protect actual retained numerical evidence, explicit unavailable fields, and diagnostic export ownership.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_io::archive::MetadataValue;
use designopt_xray::{
    JobControl, MeasureResponse, MeasuresEvaluator, XRayDomain, XRaySession, compute_optimization,
    demo, read_diagnostic_archive,
};
use ndarray::{Array2, ArrayView2};
use std::path::PathBuf;

/// Own one new temporary archive path and remove only that exact file after this behavior test.
struct TemporaryArchive(PathBuf);
impl Drop for TemporaryArchive {
    /// Restore this test's file-system write without deleting a directory or an unrelated path.
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Run two small native SSO iterations with samples and deficits retained, labels and post-trim boxes unavailable.
fn retained_session() -> XRaySession {
    let mut config = demo::configuration().unwrap();
    config.quantities[0].active = false;
    let options = config
        .optimization_options
        .get_or_insert_with(Default::default);
    options.number_samples = 12;
    options.maximum_exploration_iterations = Some(1);
    options.maximum_consolidation_iterations = Some(1);
    options.retain_history = true;
    options.save_evaluated_samples = true;
    options.save_evaluation = true;
    options.save_labels = false;
    options.save_candidate_box_before_trim = true;
    options.save_candidate_box_after_trim = false;
    let domain = XRayDomain::new(config).unwrap();
    let mut model = MeasuresEvaluator {
        evaluator: |samples: ArrayView2<'_, f64>, _parameters: &[f64]| {
            Ok(MeasureResponse::performance_only(Array2::zeros((
                samples.nrows(),
                2,
            ))))
        },
    };
    let result =
        compute_optimization(&domain, &mut model, 17, &JobControl::new(30.0).unwrap()).unwrap();
    let mut session = XRaySession::new(domain);
    session.commit_optimization(result).unwrap();
    session
}

/// Archive and reload actual sample/deficit arrays exactly, preserve unavailable fields, and refuse overwrite.
#[test]
fn retained_archive_preserves_exact_arrays_missing_fields_and_producing_inputs() {
    let mut session = retained_session();
    let native = session
        .optimization_result()
        .unwrap()
        .diagnostics
        .as_ref()
        .unwrap();
    let original_samples = native.iterations[0].samples.as_ref().unwrap().clone();
    let original_deficits = native.iterations[0]
        .evaluation
        .as_ref()
        .unwrap()
        .performance_deficit()
        .clone();
    let original_configuration = session
        .optimization_result()
        .unwrap()
        .producing_configuration
        .configuration
        .to_string();
    let mut edited = session.domain.config().clone();
    edited.parameters[0].value = 2.0;
    session.domain.replace_config(edited).unwrap();
    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let file = TemporaryArchive(std::env::temp_dir().join(format!(
        "designopt-xray-{}-{suffix}.zip",
        std::process::id()
    )));
    session.export_diagnostics(&file.0).unwrap();
    let bytes = std::fs::read(&file.0).unwrap();
    assert!(session.export_diagnostics(&file.0).is_err());
    assert_eq!(bytes, std::fs::read(&file.0).unwrap());
    let restored = read_diagnostic_archive(&file.0, &Default::default()).unwrap();
    let samples = &restored.arrays["iteration_000000_samples"];
    assert_eq!(samples.shape, vec![12, 3]);
    assert!(
        samples
            .values
            .iter()
            .zip(original_samples.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let deficits = &restored.arrays["iteration_000000_performance_deficit"];
    assert_eq!(deficits.shape, vec![12, 2]);
    assert!(
        deficits
            .values
            .iter()
            .zip(original_deficits.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(deficits.values[0], f64::NEG_INFINITY);
    assert_eq!(
        restored.arrays["iteration_000000_physical_deficit"].shape,
        vec![12, 0]
    );
    assert_eq!(
        restored.metadata["iteration_000000_labels"],
        MetadataValue::Missing
    );
    assert_eq!(
        restored.metadata["iteration_000000_box_after"],
        MetadataValue::Missing
    );
    assert_eq!(
        restored.metadata["evidence_is_current"],
        MetadataValue::Bool(false)
    );
    assert_eq!(
        restored.metadata["completed_iterations"],
        MetadataValue::Unsigned(2)
    );
    assert_eq!(
        restored.metadata["evaluated_rows"],
        MetadataValue::Unsigned(24)
    );
    assert_eq!(
        restored.metadata["producing_configuration_json"],
        MetadataValue::Text(original_configuration)
    );
    assert_eq!(
        restored.metadata["executable_model_included"],
        MetadataValue::Bool(false)
    );
    assert_eq!(
        restored.metadata["exact_continuation_supported"],
        MetadataValue::Bool(false)
    );
}

/// The archive key `effective_options_json` holds the options that the run executed.
///
/// The session requests one exploration and one consolidation iteration and no total, so the requested
/// `maximum_iterations` is unavailable and the executed total is 2.
/// Regression: the key that claims the effective options holds the requested options.
#[test]
fn archive_effective_options_state_the_executed_iteration_total() {
    let session = retained_session();
    let native = session
        .optimization_result()
        .unwrap()
        .diagnostics
        .as_ref()
        .unwrap();
    assert_eq!(native.options.maximum_iterations, None);
    let archive = session.diagnostic_archive().unwrap();
    let MetadataValue::Text(text) = &archive.metadata["effective_options_json"] else {
        panic!("effective_options_json must be text");
    };
    let effective: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(effective["maximum_iterations"], serde_json::json!(2));
    assert_eq!(
        effective["maximum_exploration_iterations"],
        serde_json::json!(1)
    );
    assert_eq!(
        effective["maximum_consolidation_iterations"],
        serde_json::json!(1)
    );
}

/// The archive marks a stage that did not run as missing and keeps the measured time of a stage that ran.
///
/// Every row of the session is acceptable, so the exploration batch trims (with every row kept) and the consolidation
/// batch meets the default `consolidation_purity = 1.0` and skips its trim.
/// Regression: a skipped trim stage reads as a measured zero duration in the archive.
#[test]
fn archive_marks_a_skipped_trim_stage_missing() {
    let session = retained_session();
    let native = session
        .optimization_result()
        .unwrap()
        .diagnostics
        .as_ref()
        .unwrap();
    assert!(native.iterations[1].trimming.is_none());
    let archive = session.diagnostic_archive().unwrap();
    assert!(matches!(
        archive.metadata["iteration_000000_trim_seconds"],
        MetadataValue::Number(_)
    ));
    assert_eq!(
        archive.metadata["iteration_000001_trim_seconds"],
        MetadataValue::Missing
    );
    assert!(matches!(
        archive.metadata["iteration_000001_total_seconds"],
        MetadataValue::Number(_)
    ));
}

/// A portable JSON restoration retains summary evidence and cannot invent omitted live diagnostic arrays.
#[test]
fn portable_session_restoration_keeps_detailed_diagnostics_unavailable() {
    let session = retained_session();
    let bytes = session.session_json().unwrap();
    let restored = XRaySession::from_session_json(
        &bytes,
        &session.domain.config().limits,
        &Default::default(),
    )
    .unwrap();
    assert!(restored.optimization_current());
    assert!(
        restored
            .optimization_result()
            .unwrap()
            .diagnostics
            .is_none()
    );
    assert!(restored.diagnostic_archive().is_err());
}
