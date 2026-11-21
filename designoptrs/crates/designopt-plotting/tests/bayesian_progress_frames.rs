//! Bayesian progress frames: band, numerically-zero test, acquisition limit, and texts against
//! the DesignOptPy reference vector; vertical range, frame size, and band domain.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AcquisitionZeroTest, BayesianAcquisitionPanel, BayesianCurve, BayesianFigureOptions,
    BayesianFrame, DesignOptError, PlotOptions, bayesian_frame_svg,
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

/// Return a two-point frame: design `[0, 1]`, mean `[0, 1]`, the given deviation at both
/// points, the objective curve `[0, 0]`, `[1, 1]`, the earlier design `[0.25, 0.5]`, and the new
/// design `[0.75, 0.5]`. `acquisition` `None` gives the initial frame; values give an iteration
/// frame with expected improvement and its zero test against the objective range 1.
fn small_frame(standard_deviation: f64, acquisition: Option<Vec<f64>>) -> BayesianFrame {
    BayesianFrame {
        title: "Bayesian optimization".into(),
        design: vec![0.0, 1.0],
        mean: vec![0.0, 1.0],
        standard_deviation: vec![standard_deviation; 2],
        mean_label: "surrogate mean".into(),
        objective_curve: Some(BayesianCurve {
            label: "objective (true)".into(),
            points: vec![[0.0, 0.0], [1.0, 1.0]],
        }),
        earlier_designs: vec![[0.25, 0.5]],
        earlier_label: "earlier design".into(),
        new_designs: vec![[0.75, 0.5]],
        acquisition: BayesianAcquisitionPanel {
            name: "expected improvement".into(),
            abbreviation: Some("EI".into()),
            values: acquisition,
            zero_test: Some(AcquisitionZeroTest {
                scale: 1.0,
                scale_label: "objective range".into(),
            }),
        },
    }
}

/// Return the `d` attribute of the first SVG element with the given class.
fn path_of(svg: &str, class: &str) -> String {
    let start = svg
        .find(&format!("class=\"{class}\" d=\""))
        .unwrap_or_else(|| panic!("the SVG has a {class} path"))
        + class.len()
        + 12;
    svg[start..start + svg[start..].find('"').expect("closing quote")].to_string()
}

/// A curve point or a design that the frame omits for a nonfinite coordinate does not set the
/// vertical range of the prediction panel.
///
/// Fixture: the two-point frame without legend; each case adds one pair `[NaN, 1e9]` as an
/// earlier design, as a new design, or as an objective-curve point. The mean line keeps its
/// screen path, and the frame counts the pair as omitted.
///
/// Regression: an omitted pair whose finite objective coordinate stretches the vertical axis and
/// flattens every drawn curve.
#[test]
fn omitted_pairs_do_not_set_the_prediction_range() {
    let plot = PlotOptions::default();
    let options = BayesianFigureOptions {
        include_legend: false,
    };
    let base = small_frame(0.1, Some(vec![0.1, 0.2]));
    let reference = bayesian_frame_svg(&base, &options, &plot).unwrap();
    let omitted = [f64::NAN, 1e9];
    for what in ["earlier design", "new design", "objective-curve point"] {
        let mut frame = base.clone();
        match what {
            "earlier design" => frame.earlier_designs.push(omitted),
            "new design" => frame.new_designs.push(omitted),
            _ => frame.objective_curve.as_mut().unwrap().points.push(omitted),
        }
        let drawn = bayesian_frame_svg(&frame, &options, &plot).unwrap();
        assert_eq!(
            path_of(&drawn.svg, "mean"),
            path_of(&reference.svg, "mean"),
            "{what}"
        );
        assert_eq!(drawn.skipped, reference.skipped + 1, "{what}");
        assert_eq!(drawn.plotted, reference.plotted, "{what}");
    }
}

/// The initial frame and an iteration frame drawn with one `PlotOptions` have one size.
///
/// Fixture: the two-point frame with legend, as the initial frame (no acquisition values, the
/// one-line panel title `acquisition`) and as an iteration frame (acquisition values, the
/// two-line panel title). The width and height of the two SVG documents agree.
///
/// Regression: a title band sized to the number of panel-title lines, so that the initial frame
/// is shorter than the iteration frames and an animation of the frames jumps.
#[test]
fn initial_and_iteration_frames_have_one_size() {
    let plot = PlotOptions::default();
    let options = BayesianFigureOptions::default();
    let root = |svg: &str| svg[..svg.find('>').expect("SVG root")].to_string();
    let initial = bayesian_frame_svg(&small_frame(0.1, None), &options, &plot).unwrap();
    let iteration =
        bayesian_frame_svg(&small_frame(0.1, Some(vec![0.1, 0.2])), &options, &plot).unwrap();
    assert!(initial.svg.contains(">acquisition<"));
    assert!(iteration.svg.contains(">dotted line: selected design<"));
    assert_eq!(root(&initial.svg), root(&iteration.svg));
}

/// A band edge `mean ± 1.96 standard_deviation` that overflows to an infinity is an input error;
/// the widest band with finite edges still draws.
///
/// Fixture: the two-point frame with the finite deviation `1e308` (1.96 times it exceeds the
/// largest `f64`) and with `9e307` (band edges about `±1.76e308`).
///
/// Regression: finite deviations whose band overflows return a figure with a band path that
/// does not start with a move command, so the uncertainty band cannot render.
#[test]
fn an_overflowing_band_is_an_input_error() {
    let plot = PlotOptions::default();
    let options = BayesianFigureOptions::default();
    let result = bayesian_frame_svg(&small_frame(1e308, None), &options, &plot);
    assert!(
        matches!(result, Err(DesignOptError::InvalidInput(_))),
        "{result:?}"
    );
    let widest = bayesian_frame_svg(&small_frame(9e307, None), &options, &plot).unwrap();
    let band = path_of(&widest.svg, "band");
    assert!(band.starts_with('M') && band.ends_with('Z'), "{band}");
    assert!(!band.contains("inf") && !band.contains("NaN"), "{band}");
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
