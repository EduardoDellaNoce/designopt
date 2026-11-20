//! Bayesian progress frames: band, numerically-zero test, acquisition limit, and texts against
//! the DesignOptPy reference vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AcquisitionZeroTest, BayesianAcquisitionPanel, BayesianCurve, BayesianFigureOptions,
    BayesianFrame, PlotOptions, bayesian_frame_svg,
};
use serde_json::Value;
use std::path::Path;

/// Read one reference vector of this crate.
fn vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return a JSON list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("numbers")
        .iter()
        .map(|v| v.as_f64().expect("number"))
        .collect()
}

/// Return a JSON list of `[x, y]` pairs.
fn pairs(value: &Value) -> Vec<[f64; 2]> {
    value
        .as_array()
        .expect("pairs")
        .iter()
        .map(|p| {
            [
                p[0].as_f64().expect("number"),
                p[1].as_f64().expect("number"),
            ]
        })
        .collect()
}

/// Return a JSON string.
fn text(value: &Value) -> String {
    value.as_str().expect("text").to_string()
}

/// Assert that two lists agree within absolute `1e-12`.
fn assert_close(actual: &[f64], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= 1e-12, "{what}: {a} differs from {e}");
    }
}

/// The 95 % band, the numerically-zero decision, the acquisition limit, and the frame texts
/// follow DesignOptPy.
///
/// Fixture: `G103-bayesian-frames.json`: the initial frame and two iteration frames of a
/// one-variable run on a five-point grid, with a model of zero mean and unit deviation (positive
/// expected improvement), with a model of mean 10 and deviation `1e-3` (expected improvement
/// exactly zero), and with a model of mean `-0.1305` and deviation `1e-3` (a tiny positive expected
/// improvement below `1e-12` times the objective range in iteration 1). Band edges and limits
/// compare with absolute tolerance `1e-12`; the zero flag and the texts exactly. The SVG holds the
/// legend texts, the initial-frame note, the acquisition panel title, and the first and last lines
/// of the zero note (the number line uses the crate number text and is not compared).
///
/// Regression: a one-sigma band, a rounding-noise curve scaled up to fill the panel, a lost
/// initial-frame note, or legend and panel texts that differ from DesignOptPy.
#[test]
fn frame_band_and_acquisition_decisions_match_the_reference_vector() {
    let plot = PlotOptions::default();
    for case in vector("G103-bayesian-frames.json")["cases"]
        .as_array()
        .expect("cases")
    {
        let name = text(&case["name"]);
        for (index, expected) in case["frames"]
            .as_array()
            .expect("frames")
            .iter()
            .enumerate()
        {
            let what = format!("{name}, frame {index}");
            let design = numbers(&expected["design"]);
            let objective = numbers(&expected["objective"]);
            let frame = BayesianFrame {
                title: text(&expected["title"]),
                design: design.clone(),
                mean: numbers(&expected["mean"]),
                standard_deviation: numbers(&expected["standard_deviation"]),
                mean_label: text(&expected["mean_label"]),
                objective_curve: Some(BayesianCurve {
                    label: "objective (true)".into(),
                    points: design
                        .iter()
                        .zip(&objective)
                        .map(|(&x, &y)| [x, y])
                        .collect(),
                }),
                earlier_designs: pairs(&expected["earlier_designs"]),
                earlier_label: text(&expected["earlier_label"]),
                new_designs: pairs(&expected["new_designs"]),
                acquisition: BayesianAcquisitionPanel {
                    name: "expected improvement".into(),
                    abbreviation: Some("EI".into()),
                    values: expected["acquisition_values"]
                        .as_array()
                        .map(|_| numbers(&expected["acquisition_values"])),
                    zero_test: Some(AcquisitionZeroTest {
                        scale: expected["objective_scale"].as_f64().expect("scale"),
                        scale_label: "objective range".into(),
                    }),
                },
            };
            let (low, high) = frame.interval_95();
            assert_close(&low, &numbers(&expected["interval_95_lower"]), &what);
            assert_close(&high, &numbers(&expected["interval_95_upper"]), &what);
            assert_eq!(
                frame.acquisition.is_numerically_zero(),
                expected["numerically_zero"].as_bool().expect("flag"),
                "{what}"
            );
            assert_close(
                &[frame.acquisition.upper_limit()],
                &[expected["upper_limit"].as_f64().expect("limit")],
                &what,
            );
            let svg = bayesian_frame_svg(&frame, &BayesianFigureOptions::default(), &plot)
                .unwrap()
                .svg;
            for entry in expected["legend"].as_array().expect("legend") {
                assert!(
                    svg.contains(&format!(">{}<", text(entry))),
                    "{what}: legend {entry}"
                );
            }
            for line in text(&expected["acquisition_title"]).split('\n') {
                assert!(svg.contains(&format!(">{line}<")), "{what}: title {line}");
            }
            let notes = expected["acquisition_notes"].as_array().expect("notes");
            for note in notes {
                let lines: Vec<&str> = note.as_str().expect("note").split('\n').collect();
                assert!(svg.contains(&format!(">{}<", lines[0])), "{what}: {note}");
                let last = lines[lines.len() - 1];
                assert!(svg.contains(&format!(">{last}<")), "{what}: {note}");
            }
            if notes.is_empty() {
                assert!(!svg.contains("numerically zero"), "{what}");
                assert!(!svg.contains("not evaluated"), "{what}");
            }
        }
    }
}
