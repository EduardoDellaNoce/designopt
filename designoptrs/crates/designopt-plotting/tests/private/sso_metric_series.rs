//! Private tests of the derived series of the single-run SSO views against DesignOptPy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Run, Timing, measure_cap, relative_change_series, time_rows, time_text};
use crate::style::FigureColumn;
use crate::{SsoPhase, SsoRunHistory, SsoRunKind, SsoStage, StageTimeSeries};
use std::path::Path;

/// Return the inputs of the derived series of the box (`component = false`) or component
/// fixture of `tests/sso_metric_views.rs`: measures, purity, phases, and stage times.
fn fixture(component: bool) -> SsoRunHistory {
    let table: &[(SsoStage, f64)] = if component {
        &[
            (SsoStage::AdaptGrowthRate, 0.0001),
            (SsoStage::Grow, 0.0002),
            (SsoStage::Generate, 0.015),
            (SsoStage::Evaluate, 0.04),
            (SsoStage::Label, 0.004),
            (SsoStage::Count, 0.0025),
            (SsoStage::Shape, 0.0021),
            (SsoStage::Prepare, 0.0012),
            (SsoStage::TrimmingOrder, 0.0008),
            (SsoStage::Trim, 0.0078),
            (SsoStage::Leanness, 0.0003),
            (SsoStage::Measure, 0.006),
            (SsoStage::Convergence, 0.0001),
        ]
    } else {
        &[
            (SsoStage::AdaptGrowthRate, 0.0008),
            (SsoStage::Grow, 0.0012),
            (SsoStage::Generate, 0.015),
            (SsoStage::Evaluate, 0.04),
            (SsoStage::Label, 0.004),
            (SsoStage::Count, 0.0025),
            (SsoStage::Measure, 0.006),
            (SsoStage::Trim, 0.01),
            (SsoStage::Convergence, 0.0005),
        ]
    };
    SsoRunHistory {
        kind: if component {
            SsoRunKind::Component
        } else {
            SsoRunKind::Box
        },
        phase: [0, 0, 0, 1, 1]
            .map(|p| {
                if p == 0 {
                    SsoPhase::Exploration
                } else {
                    SsoPhase::Consolidation
                }
            })
            .to_vec(),
        evaluations: vec![20; 5],
        cumulative_evaluations: vec![20, 40, 60, 80, 100],
        purity: vec![0.5, 0.6, 0.75, 0.9, 1.0],
        measure_before_trim: vec![100.0, 2.0, 2.4, 1.6, 1.5],
        measure_after_trim: vec![1.0, 1.5, 1.8, 1.5, 1.5],
        growth_rate: vec![0.1, 0.12, 0.1, f64::NAN, f64::NAN],
        cumulative_time: vec![0.1, 0.2, 0.3, 0.4, 0.5],
        time_elapsed_iteration: Some(vec![0.1; 5]),
        stage_times: table
            .iter()
            .map(|&(stage, seconds)| StageTimeSeries {
                stage,
                seconds: vec![seconds; 5],
            })
            .collect(),
        ..SsoRunHistory::default()
    }
}

/// Decode a reference float, with the plan tag for NaN.
fn float(value: &serde_json::Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

/// Compare two floats with relative tolerance 1e-12; NaN positions must agree.
fn close(actual: f64, expected: f64) -> bool {
    (actual.is_nan() && expected.is_nan())
        || (actual - expected).abs() <= 1e-12 * expected.abs().max(f64::MIN_POSITIVE)
}

/// The relative change, the kept fraction, the purity, the vertical limits of
/// `TotalMeasureRelativeChange`, the consolidation start, the measure cap, and the rows of
/// `TotalTimeElapsed` equal those of DesignOptPy (`G015-metric-views.json`, box and component
/// cases). Floats compare with relative tolerance 1e-12 and NaN positions exactly; labels and
/// texts compare exactly.
///
/// Regression: derived values that differ from DesignOptPy.
#[test]
fn derived_series_match_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G015-metric-views.json");
    let vectors: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        if name == "sparse" {
            continue;
        }
        let history = fixture(name == "component");
        let run = Run::new(&history, FigureColumn::Full);
        let series = relative_change_series(&run);
        let expected = &case["relative_change"];
        for (actual, key) in [
            (&series.change, "change"),
            (&series.kept, "kept"),
            (&run.purity, "purity"),
        ] {
            let reference: Vec<f64> = expected[key]
                .as_array()
                .unwrap()
                .iter()
                .map(float)
                .collect();
            assert_eq!(actual.len(), reference.len(), "{name} {key}");
            for (a, e) in actual.iter().zip(&reference) {
                assert!(close(*a, *e), "{name} {key}: {a} != {e}");
            }
        }
        let limits: Vec<f64> = case["relative_change_limits"]
            .as_array()
            .unwrap()
            .iter()
            .map(float)
            .collect();
        assert!(close(series.limits[0], limits[0]) && close(series.limits[1], limits[1]));
        assert!(close(
            run.consolidation_start.unwrap(),
            float(&case["consolidation_start"])
        ));
        assert!(close(
            measure_cap(&run, None).unwrap(),
            float(&case["measure_cap"])
        ));
        let timing = Timing::new(&history);
        let rows = time_rows(&timing);
        let actual: Vec<(usize, &super::TimeRow)> = rows
            .top
            .iter()
            .map(|row| (0, row))
            .chain(rows.detail.iter().flatten().map(|row| (1, row)))
            .collect();
        let expected = case["total_time_rows"].as_array().unwrap();
        assert_eq!(actual.len(), expected.len(), "{name} rows");
        for ((panel, row), reference) in actual.iter().zip(expected) {
            assert_eq!(row.label, reference["label"].as_str().unwrap(), "{name}");
            assert!(
                close(row.total, float(&reference["total"])),
                "{name} {}",
                row.label
            );
            assert_eq!(
                time_text(row.total, timing.run_time),
                reference["text"].as_str().unwrap()
            );
            assert_eq!(*panel as u64, reference["panel"].as_u64().unwrap());
        }
    }
}
