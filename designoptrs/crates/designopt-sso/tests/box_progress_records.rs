//! Protect the progress records that box SSO writes through the `log` facade.
//!
//! `log::set_logger` installs one backend for the whole test process and cannot be undone,
//! so this file holds exactly one test. No other test of this binary sees the capture or its level.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Mutex;

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_sso::{BoxSsoOptions, SsoTerminationReason, optimize_box_seeded};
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

/// A box run whose every batch is bad writes, for each iteration, one DEBUG count record, one WARN
/// rollback record, and one INFO summary, and then one final warning about the missing acceptable design.
/// Exploration rollbacks name the reduced growth rate. The records do not depend on `retain_history`.
///
/// Fixture: domain `[0, 1]`, initial box `[0.5, 0.5]`, 8 samples, 2 exploration iterations and 1 consolidation
/// iteration, adaptive growth on. Every batch has no acceptable row, so every batch rolls back, and
/// consolidation stops after its first batch.
///
/// Regression: lost SSO progress, a record that depends on `retain_history`, or a missing final warning.
#[test]
fn box_runs_write_counts_rollbacks_summaries_and_the_no_acceptable_warning() {
    log::set_logger(&CAPTURE).unwrap();
    log::set_max_level(LevelFilter::Trace);
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = DesignBox::new(array![0.5], array![0.5]).unwrap();
    let options = BoxSsoOptions {
        number_samples: 8,
        maximum_exploration_iterations: Some(2),
        maximum_consolidation_iterations: Some(1),
        retain_history: false,
        ..Default::default()
    };
    let result = optimize_box_seeded(&mut all_bad, &initial, &domain, &options, 3).unwrap();
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::NoValidSample
    );
    assert!(result.iterations.is_empty());

    let records: Vec<(Level, String)> = RECORDS
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, target, _)| target == "designopt_sso::workflow")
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
    assert!(
        counts
            .iter()
            .all(|text| text.contains("acceptable=0") && text.contains("joint=0"))
    );

    let warnings = at(Level::Warn);
    let rollbacks: Vec<&str> = warnings
        .iter()
        .copied()
        .filter(|text| text.starts_with("box SSO ") && text.contains("kept the prior box"))
        .collect();
    assert_eq!(rollbacks.len(), 3, "{warnings:?}");
    assert!(rollbacks[..2].iter().all(|text| {
        text.starts_with("box SSO exploration ")
            && text.contains("; the growth rate is reduced to ")
    }));
    assert!(rollbacks[2].starts_with("box SSO consolidation iteration 1 "));
    assert!(!rollbacks[2].contains("growth rate"));
    let final_warning = "box SSO found no acceptable sampled design in any iteration; \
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
        "box SSO exploration iteration 1: purity=0 ",
        "box SSO exploration iteration 2: purity=0 ",
        "box SSO consolidation iteration 1: purity=0 ",
    ]) {
        assert!(summary.starts_with(start), "{summary}");
    }
}
