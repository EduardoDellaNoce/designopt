//! Protect the progress records that component SSO writes through the `log` facade.
//!
//! `log::set_logger` installs one backend for the whole test process and cannot be undone,
//! so this file holds exactly one test. No other test of this binary sees the capture or its level.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Mutex;

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, ComponentTerminationReason,
    initialize_component_regions, optimize_components_seeded,
};
use log::{Level, LevelFilter, Log, Metadata, Record};
use ndarray::{Array2, ArrayView2, array};

/// Every record of the process as (level, target, message), in write order.
static RECORDS: Mutex<Vec<(Level, String, String)>> = Mutex::new(Vec::new());

/// A `log` backend that keeps every record in [`RECORDS`].
struct Capture;

impl Log for Capture {
    /// Accept every record. The test sets the process threshold to `Trace`.
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    /// Keep the level, the target, and the formatted message of the record.
    fn log(&self, record: &Record<'_>) {
        RECORDS.lock().unwrap().push((
            record.level(),
            record.target().to_owned(),
            record.args().to_string(),
        ));
    }

    /// Do nothing: the records stay in memory.
    fn flush(&self) {}
}

/// The capture backend that the test installs.
static CAPTURE: Capture = Capture;

/// Reject every design: one performance deficit `+1` per row, no physical feasibility requirement.
fn all_bad(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::ones((samples.nrows(), 1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// A component run whose every batch is bad writes, for each iteration, one DEBUG count record, one WARN
/// rollback record, and one INFO summary, and then one final warning about the missing acceptable design.
/// Exploration rollbacks name the reduced growth rate. No sampler reaches its cap, so no sampling-limit
/// record appears. The records do not depend on `retain_iterations`.
///
/// Fixture: two scalar box components on `[0, 1]^2` from the initial box `[0.1, 0.4]^2` (the layout of
/// `tests/component_workflow.rs`), 8 samples, 2 exploration iterations and 1 consolidation iteration,
/// no padding, adaptive growth on.
///
/// Regression: lost component progress, a record that depends on `retain_iterations`, or a missing final warning.
#[test]
fn component_runs_write_counts_rollbacks_and_summaries() {
    log::set_logger(&CAPTURE).unwrap();
    log::set_max_level(LevelFilter::Trace);
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let layout = ComponentLayout::new(vec![vec![1], vec![0]], 2).unwrap();
    let initial = DesignBox::new(array![0.1, 0.1], array![0.4, 0.4]).unwrap();
    let regions = initialize_component_regions(
        &initial,
        &domain,
        &layout,
        &[
            ComponentRegionKind::BoundingBox,
            ComponentRegionKind::BoundingBox,
        ],
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let options = ComponentSsoOptions {
        number_samples: 8,
        maximum_exploration_iterations: Some(2),
        maximum_consolidation_iterations: Some(1),
        use_padding: false,
        retain_iterations: false,
        ..ComponentSsoOptions::default()
    };
    let result =
        optimize_components_seeded(&mut all_bad, &regions, &domain, &layout, &options, 5).unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::NoValidSample
    );
    assert!(result.iterations.is_empty());

    let records: Vec<(Level, String)> = RECORDS
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, target, _)| target == "designopt_sso::components")
        .map(|(level, _, message)| (*level, message.clone()))
        .collect();
    let at = |level: Level| -> Vec<&str> {
        records
            .iter()
            .filter(|(record_level, _)| *record_level == level)
            .map(|(_, message)| message.as_str())
            .collect()
    };

    let counts = at(Level::Debug);
    assert_eq!(counts.len(), 3, "{counts:?}");
    assert!(counts.iter().all(|text| {
        text.contains("padding=0") && text.contains("acceptable=0") && text.contains("joint=0")
    }));

    let warnings = at(Level::Warn);
    assert!(
        !warnings
            .iter()
            .any(|text| text.contains("stopped at a sampling limit")),
        "{warnings:?}"
    );
    let rollbacks: Vec<&str> = warnings
        .iter()
        .copied()
        .filter(|text| text.contains("kept the prior regions"))
        .collect();
    assert_eq!(rollbacks.len(), 3, "{warnings:?}");
    assert!(rollbacks[..2].iter().all(|text| {
        text.starts_with("component SSO exploration ")
            && text.contains("; the growth rate is reduced to ")
    }));
    assert!(rollbacks[2].starts_with("component SSO consolidation iteration 1 "));
    assert!(!rollbacks[2].contains("growth rate"));
    let final_warning = "component SSO found no acceptable sampled design in any iteration; \
                         check that the initial design satisfies the requirements";
    assert_eq!(
        warnings
            .iter()
            .filter(|text| **text == final_warning)
            .count(),
        1
    );

    let summaries = at(Level::Info);
    assert_eq!(summaries.len(), 3, "{summaries:?}");
    for (summary, start) in summaries.iter().zip([
        "component SSO exploration iteration 1: purity=0 ",
        "component SSO exploration iteration 2: purity=0 ",
        "component SSO consolidation iteration 1: purity=0 ",
    ]) {
        assert!(summary.starts_with(start), "{summary}");
    }
}
