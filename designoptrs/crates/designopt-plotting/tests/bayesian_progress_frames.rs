//! Bayesian progress frames and the Bayesian history view against DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AcquisitionZeroTest, AxisScale, BayesianAcquisitionPanel, BayesianCurve, BayesianFigureOptions,
    BayesianFrame, BayesianHistory, BayesianHistoryRecord, DesignOptError, PlotOptions,
    bayesian_frame_svg, bayesian_history_svg,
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

/// Return a reference-vector number; the tag `{"state": "nonfinite", "value": "nan"}` is NaN.
fn tagged_number(value: &Value) -> f64 {
    match value.get("value").and_then(Value::as_str) {
        Some("nan") => f64::NAN,
        Some(other) => panic!("unknown nonfinite tag {other}"),
        None => value.as_f64().expect("number"),
    }
}

/// Return a JSON list of `[x, y]` pairs whose entries may be NaN tags.
fn tagged_pairs(value: &Value) -> Vec<[f64; 2]> {
    value
        .as_array()
        .expect("pairs")
        .iter()
        .map(|p| [tagged_number(&p[0]), tagged_number(&p[1])])
        .collect()
}

/// Return the centers of the circles of the first SVG group with the given class.
fn group_circles(svg: &str, class: &str) -> Vec<(f64, f64)> {
    let start = svg
        .find(&format!("<g class=\"{class}\">"))
        .unwrap_or_else(|| panic!("the SVG has a {class} group"));
    let group = &svg[start..start + svg[start..].find("</g>").expect("group end")];
    let attribute = |circle: &str, name: &str| -> f64 {
        let from = circle.find(&format!("{name}=\"")).expect("attribute") + name.len() + 2;
        circle[from..from + circle[from..].find('"').expect("quote")]
            .parse()
            .expect("number")
    };
    group
        .split("<circle ")
        .skip(1)
        .map(|circle| (attribute(circle, "cx"), attribute(circle, "cy")))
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

/// Return a two-point frame: `None` acquisition gives the initial frame, values an iteration frame.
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
            acquisition_kind: designopt_plotting::BayesianScoreKind::Acquisition,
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

/// A pair omitted for a nonfinite coordinate does not set the vertical range of the prediction.
#[test]
fn omitted_pairs_do_not_set_the_prediction_range() {
    let plot = PlotOptions::default();
    let options = BayesianFigureOptions {
        include_legend: false,
    };
    let base = small_frame(0.1, Some(vec![0.1, 0.2]));
    let reference = bayesian_frame_svg(&base, &options, &plot).unwrap();
    // The finite 1e9 would stretch the vertical axis and change the mean path if it set the range.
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
#[test]
fn initial_and_iteration_frames_have_one_size() {
    let plot = PlotOptions::default();
    let options = BayesianFigureOptions::default();
    let root = |svg: &str| svg[..svg.find('>').expect("SVG root")].to_string();
    let initial = bayesian_frame_svg(&small_frame(0.1, None), &options, &plot).unwrap();
    let iteration =
        bayesian_frame_svg(&small_frame(0.1, Some(vec![0.1, 0.2])), &options, &plot).unwrap();
    // The initial panel title has one line and the iteration title two.
    assert!(initial.svg.contains(">acquisition<"));
    assert!(iteration.svg.contains(">dotted line: selected design<"));
    assert_eq!(root(&initial.svg), root(&iteration.svg));
}

/// A band edge `mean ± 1.96 standard_deviation` that overflows is an input error.
#[test]
fn an_overflowing_band_is_an_input_error() {
    let plot = PlotOptions::default();
    let options = BayesianFigureOptions::default();
    // 1.96 times 1e308 exceeds `f64::MAX`; 9e307 gives finite band edges of about ±1.76e308.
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

/// The 95 % band, the zero decision, the acquisition limit, and the texts follow DesignOptPy.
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
                    acquisition_kind: designopt_plotting::BayesianScoreKind::Acquisition,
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
            // The number line of a zero note uses the crate number text, so it is not compared.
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

/// The history view matches the DesignOptPy points, gaps, title, and objective-axis scale.
#[test]
fn history_points_and_gaps_match_the_reference_vector() {
    for case in vector("G104-bayesian-history.json")["cases"]
        .as_array()
        .expect("cases")
    {
        let name = text(&case["name"]);
        let history = BayesianHistory {
            initial_objective_value: case["initial_objective_value"].as_f64(),
            records: case["records"]
                .as_array()
                .expect("records")
                .iter()
                .map(|record| BayesianHistoryRecord {
                    iteration: record["iteration"].as_u64().expect("iteration") as usize,
                    objective_value: record["objective_value"].as_f64().expect("value"),
                    predicted_improvement: numbers(&record["predicted_improvement"]),
                    acquisition_kind: designopt_plotting::BayesianScoreKind::Acquisition,
                })
                .collect(),
            n_iterations: case["n_iterations"].as_u64().expect("count") as usize,
        };
        let flat = |points: &[[f64; 2]]| points.iter().flatten().copied().collect::<Vec<f64>>();
        for (points, key) in [
            (history.objective_points(), "objective"),
            (history.acquisition_points(), "acquisition"),
        ] {
            let expected = tagged_pairs(&case[format!("{key}_points")]);
            let (actual, wanted) = (flat(&points), flat(&expected));
            assert_eq!(actual.len(), wanted.len(), "{name}: {key} points");
            for (a, e) in actual.iter().zip(&wanted) {
                assert!(
                    (a.is_nan() && e.is_nan()) || (a - e).abs() <= 1e-12,
                    "{name}: {key} point {a} differs from {e}"
                );
            }
            let segments: Vec<Vec<usize>> =
                serde_json::from_value(case[format!("{key}_segments")].clone()).expect("segments");
            assert_eq!(
                BayesianHistory::segments(&points),
                segments,
                "{name}: {key}"
            );
        }
        assert_eq!(
            history.objective_axis_is_logarithmic(),
            case["objective_axis_logarithmic"].as_bool().expect("flag"),
            "{name}"
        );
        let svg = bayesian_history_svg(
            &history,
            &BayesianFigureOptions::default(),
            &PlotOptions::default(),
        )
        .unwrap()
        .svg;
        assert!(
            svg.contains(&format!(">{}<", text(&case["title"]))),
            "{name}"
        );
        assert_eq!(
            svg.contains(">no retained acquisition iteration<"),
            case["no_record_note"].as_bool().expect("flag"),
            "{name}"
        );
        for (class, points) in [
            ("best-objective-line", history.objective_points()),
            ("largest-acquisition-line", history.acquisition_points()),
        ] {
            let lines = BayesianHistory::segments(&points)
                .iter()
                .filter(|segment| segment.len() > 1)
                .count();
            assert_eq!(
                path_of(&svg, class).matches('M').count(),
                lines,
                "{name}: {class}"
            );
        }
        // Values 1000, 10, 0.5: the 10-to-0.5 distance is log10(20) / 2 times the first.
        // On a linear axis this ratio would be about 0.01. Centers carry two decimals.
        if history.objective_axis_is_logarithmic() {
            let markers = group_circles(&svg, "best-objective");
            assert_eq!(markers.len(), 3, "{name}");
            let (first, second) = (markers[1].1 - markers[0].1, markers[2].1 - markers[1].1);
            assert!(first > 0.0, "{name}: {markers:?}");
            assert!(
                (second - first * 20f64.log10() / 2.0).abs() <= 0.02,
                "{name}: {markers:?}"
            );
        }
    }
}

/// The history view rejects a caller axis scale that is not linear, because it chooses its own.
#[test]
fn history_view_rejects_a_caller_axis_scale() {
    let history = BayesianHistory {
        initial_objective_value: Some(0.8),
        records: vec![BayesianHistoryRecord {
            iteration: 1,
            objective_value: 0.5,
            predicted_improvement: vec![0.3, 0.2],
            acquisition_kind: designopt_plotting::BayesianScoreKind::Acquisition,
        }],
        n_iterations: 1,
    };
    let options = BayesianFigureOptions::default();
    let logarithmic = PlotOptions {
        y_scale: AxisScale::Log,
        ..PlotOptions::default()
    };
    assert!(matches!(
        bayesian_history_svg(&history, &options, &logarithmic),
        Err(DesignOptError::InvalidInput(_))
    ));
    let plot = bayesian_history_svg(&history, &options, &PlotOptions::default()).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (3, 0));
}

/// Under modeled feasibility, the frame and history views name the plotted score by its kind.
#[test]
fn modeled_feasibility_texts_follow_the_score_kind() {
    use designopt_plotting::BayesianScoreKind;
    let plot = PlotOptions::default();
    let options = BayesianFigureOptions::default();
    let mut weighted = small_frame(0.1, Some(vec![0.2, 0.4]));
    weighted.acquisition.acquisition_kind = BayesianScoreKind::FeasibilityWeighted;
    let svg = bayesian_frame_svg(&weighted, &options, &plot).unwrap().svg;
    assert!(svg.contains("EI × PF"), "{svg}");
    assert!(
        svg.contains("acquisition: expected improvement (EI) × probability of feasibility (PF)")
    );
    assert!(svg.contains("of the previous models; dotted line: selected design"));

    let mut feasibility = small_frame(0.1, Some(vec![0.2, 0.4]));
    feasibility.acquisition.acquisition_kind = BayesianScoreKind::Feasibility;
    let svg = bayesian_frame_svg(&feasibility, &options, &plot)
        .unwrap()
        .svg;
    assert!(svg.contains("probability of"));
    assert!(
        svg.contains("acquisition: probability of feasibility (PF); no feasible observation yet")
    );
    assert!(svg.contains("of the previous models; dotted line: selected design"));

    let history = BayesianHistory {
        initial_objective_value: Some(0.0025),
        records: vec![
            BayesianHistoryRecord {
                iteration: 1,
                objective_value: 0.0025,
                predicted_improvement: vec![0.457, 0.401, 0.463],
                acquisition_kind: BayesianScoreKind::Feasibility,
            },
            BayesianHistoryRecord {
                iteration: 2,
                objective_value: 0.09,
                predicted_improvement: vec![0.069, 0.049, 0.008],
                acquisition_kind: BayesianScoreKind::FeasibilityWeighted,
            },
        ],
        n_iterations: 2,
    };
    let series = history.acquisition_series();
    assert_eq!(series.len(), 2);
    assert_eq!(series[0].0, BayesianScoreKind::FeasibilityWeighted);
    assert_eq!(series[0].1, vec![[2.0, 0.069]]);
    assert_eq!(series[1].0, BayesianScoreKind::Feasibility);
    assert_eq!(series[1].1, vec![[1.0, 0.463]]);
    let history_plot = PlotOptions {
        height: 260,
        ..PlotOptions::default()
    };
    let svg = bayesian_history_svg(&history, &options, &history_plot)
        .unwrap()
        .svg;
    assert!(svg.contains("search score"));
    assert!(svg.contains("largest search score among the candidates of each iteration"));
    assert!(
        svg.contains(
            "diamonds: acquisition × PF; squares: PF alone; PF: probability of feasibility"
        )
    );
    assert!(svg.contains("largest PF (no feasible observation yet)"));
    assert!(svg.contains("largest acquisition × PF"));
    // One point per kind: neither series draws a line, so no line joins the two kinds.
    assert_eq!(path_of(&svg, "largest-feasibility-weighted-line"), "");
    assert_eq!(path_of(&svg, "largest-feasibility-line"), "");
}
