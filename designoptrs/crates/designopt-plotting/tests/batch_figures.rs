//! Behavior tests of the batch comparison and sensitivity figures and of the export folder names:
//! view set, run names, roles, value source, clipped growth rates, tied fronts, logarithmic axis
//! limits at the ends of the `f64` range, and the DesignOptPy reference vector of the folder names.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::batch::{
    BatchFigureRun, BatchMeasureScale, BatchViewOptions, SensitivityPoint, SensitivityView,
    batch_comparison_svgs, batch_sensitivity_svg, export_component,
};
use designopt_plotting::{DesignOptError, SsoPhase, SsoRunHistory, SsoRunKind};
use serde_json::Value;
use std::path::Path;

/// Return a one-iteration box history with the given total evaluations, purity, and measure;
/// every per-iteration series has one value (the history contract).
fn one_iteration(cost: usize, purity: f64, measure: f64) -> SsoRunHistory {
    SsoRunHistory {
        kind: SsoRunKind::Box,
        phase: vec![SsoPhase::Exploration],
        evaluations: vec![cost],
        cumulative_evaluations: vec![cost],
        purity: vec![purity],
        measure_before_trim: vec![measure],
        measure_after_trim: vec![measure],
        growth_rate: vec![f64::NAN],
        cumulative_time: vec![0.0],
        ..SsoRunHistory::default()
    }
}

/// Return the runs of the given IDs and histories, each its own family and not a reference.
fn batch<'a>(ids: &'a [&'a str], histories: &'a [SsoRunHistory]) -> Vec<BatchFigureRun<'a>> {
    ids.iter()
        .zip(histories)
        .map(|(id, history)| BatchFigureRun {
            id,
            family: id,
            history,
            is_reference: false,
        })
        .collect()
}

/// Parse an SVG view as XML and return its text, so a malformed view fails the test.
fn parsed(svg: &str) -> &str {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Eof) => break,
            Ok(_) => {}
            Err(error) => panic!("view is not well-formed XML: {error}"),
        }
    }
    svg
}

/// Return a box history with the given measures, 10 evaluations per iteration, and purity 1; every
/// per-iteration series has one value per measure (the history contract).
fn history(measures: &[f64]) -> SsoRunHistory {
    let n = measures.len();
    SsoRunHistory {
        kind: SsoRunKind::Box,
        phase: vec![SsoPhase::Exploration; n],
        evaluations: vec![10; n],
        cumulative_evaluations: (1..=n).map(|k| 10 * k).collect(),
        purity: vec![1.0; n],
        measure_before_trim: measures.to_vec(),
        measure_after_trim: measures.to_vec(),
        growth_rate: vec![f64::NAN; n],
        cumulative_time: vec![0.0; n],
        ..SsoRunHistory::default()
    }
}

/// Return the number of circle markers of panel `index` of an SVG view whose center lies inside
/// the data rectangle of that panel (its clip rectangle), with a tolerance of 0.01 pixel for the
/// rounding of the SVG coordinates. A panel can draw a marker outside its rectangle; the clip path
/// then hides it.
fn circles_inside(svg: &str, index: usize) -> usize {
    let number = |tag: &str, name: &str| -> f64 {
        let value = tag.split(&format!(" {name}=\"")).nth(1).expect(name);
        value.split('"').next().unwrap().parse().expect(name)
    };
    let clip = svg
        .split(&format!("<clipPath id=\"panel-{index}\"><rect"))
        .nth(1)
        .expect("clip rectangle");
    let [x, y, width, height] = ["x", "y", "width", "height"].map(|name| number(clip, name));
    let group = svg
        .split(&format!("<g clip-path=\"url(#panel-{index})\">"))
        .nth(1)
        .expect("panel group");
    group
        .split("</g>")
        .next()
        .unwrap()
        .split("<circle")
        .skip(1)
        .filter(|tag| {
            let (cx, cy) = (number(tag, "cx"), number(tag, "cy"));
            (x - 0.01..=x + width + 0.01).contains(&cx)
                && (y - 0.01..=y + height + 0.01).contains(&cy)
        })
        .count()
}

/// Return whether an SVG holds a nonfinite number as a word (`NaN`, `inf`).
fn has_nonfinite_text(svg: &str) -> bool {
    svg.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| word == "NaN" || word == "inf")
}

/// Three runs with costs 9, 9, and 12 give the three comparison views; with costs 9, 9, and 9 the
/// cost view is left out. Every run ID is a row name of the final-value view, and the ID `c^2`
/// is drawn as typed, without a superscript. Fixture: one-iteration histories with purity 1 and
/// measures 1, 2, 3.
///
/// Regression: a cost view of one column of points, a run that loses its name, or an ID drawn as
/// a superscript.
#[test]
fn comparison_views_name_every_run_and_skip_a_single_cost() {
    let ids = ["a", "b", "c^2"];
    let options = BatchViewOptions::default();
    let spread = [
        one_iteration(9, 1.0, 1.0),
        one_iteration(9, 1.0, 2.0),
        one_iteration(12, 1.0, 3.0),
    ];
    let views = batch_comparison_svgs(
        &batch(&ids, &spread),
        None,
        &BatchMeasureScale::default(),
        &options,
    )
    .unwrap();
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "PerformanceComparison-Evaluations",
            "PerformanceComparison-Cost",
            "PerformanceComparisonFinal"
        ]
    );
    let final_view = parsed(&views[2].plot.svg);
    for id in ["a", "b"] {
        assert!(final_view.contains(&format!(">{id}</text>")), "row {id}");
    }
    assert!(final_view.contains(">c^\u{2060}2</text>"), "row c^2");
    assert!(!final_view.contains("c<tspan baseline-shift"));
    let same = [
        one_iteration(9, 1.0, 1.0),
        one_iteration(9, 1.0, 2.0),
        one_iteration(9, 1.0, 3.0),
    ];
    let views = batch_comparison_svgs(
        &batch(&ids, &same),
        None,
        &BatchMeasureScale::default(),
        &options,
    )
    .unwrap();
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "PerformanceComparison-Evaluations",
            "PerformanceComparisonFinal"
        ]
    );
    for view in &views {
        parsed(&view.plot.svg);
    }
}

/// Seven runs `a` to `g`: `a` and `b` have the same total evaluations and the same largest last
/// measure, and the five others have more evaluations and less measure. With more than six runs,
/// the non-dominated runs keep a color, so the evaluation view legend holds `a (non-dominated)`
/// and `b (non-dominated)` and no such entry for `c` to `g`. Fixture: one-iteration histories.
///
/// Regression: only the first of two exactly tied runs is shown as non-dominated.
#[test]
fn tied_runs_are_both_non_dominated() {
    let ids = ["a", "b", "c", "d", "e", "f", "g"];
    let histories: Vec<SsoRunHistory> = (0..7)
        .map(|i| {
            if i < 2 {
                one_iteration(10, 1.0, 5.0)
            } else {
                one_iteration(18 + i, 1.0, (i - 1) as f64)
            }
        })
        .collect();
    let views = batch_comparison_svgs(
        &batch(&ids, &histories),
        None,
        &BatchMeasureScale::default(),
        &BatchViewOptions::default(),
    )
    .unwrap();
    let svg = parsed(&views[0].plot.svg);
    assert!(svg.contains(">a (non-dominated)</text>"));
    assert!(svg.contains(">b (non-dominated)</text>"));
    for id in ["c", "d", "e", "f", "g"] {
        assert!(
            !svg.contains(&format!(">{id} (non-dominated)</text>")),
            "{id}"
        );
    }
    assert!(svg.contains(">other runs (5)</text>"));
}

/// Return a sensitivity point of a run with the given option value and last values.
fn point(value: f64, measure: f64, evaluations: f64, purity: f64) -> SensitivityPoint {
    SensitivityPoint {
        option_value: value,
        measure,
        evaluations,
        purity,
        started_rate: None,
    }
}

/// A view with the reference `base` (`gain` 1), the individual run `gain` 2, one other run, and
/// one other run with an infinite total draws the three roles and names the value source:
/// `(executed)` or `(declared)` ends the axis label, and `requested` is an input error. The
/// infinite total draws nothing, counts in `skipped`, and keeps every axis finite.
///
/// Regression: lost roles, a wrong source label, or a nonfinite axis limit from an unavailable
/// total.
#[test]
fn sensitivity_view_draws_roles_and_the_value_source() {
    let reference = point(1.0, 2.0, 40.0, 1.0);
    let individual = [reference, point(2.0, 2.5, 50.0, 0.95)];
    let others = [
        point(3.0, 2.8, 60.0, 1.0),
        point(4.0, 3.0, f64::INFINITY, 1.0),
    ];
    let view = |source| SensitivityView {
        option_name: "gain",
        reference_id: "base",
        value_source: source,
        reference,
        individual: &individual,
        others: &others,
    };
    let scale = BatchMeasureScale::default();
    let options = BatchViewOptions::default();
    for source in ["executed", "declared"] {
        let plot = batch_sensitivity_svg(&view(source), &scale, &options).unwrap();
        let svg = parsed(&plot.svg);
        assert!(svg.contains(">only gain changed</text>"));
        assert!(svg.contains(">reference run base</text>"));
        assert!(svg.contains(">other runs (other options differ)</text>"));
        assert!(svg.contains(&format!("option gain ({source})</text>")));
        assert!(plot.skipped >= 1);
        assert!(!has_nonfinite_text(svg));
    }
    assert!(matches!(
        batch_sensitivity_svg(&view("requested"), &scale, &options),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// A `growth_rate` view with the reference `base` (option value 0.1, started rate 0.1) and the
/// individual run `high` (option value 0.3, started rate `0.3 * (1 - 1e-7)`): one tolerance
/// (relative `1e-9`, absolute `1e-12`) finds the clipped run for the line rule and the marks, so
/// the axis label ends with `(declared, before clipping)` and the caption names the clipped rate.
///
/// Regression: a run that is marked as clipped but keeps its line, so the label and the caption
/// disagree.
#[test]
fn one_tolerance_decides_the_line_and_the_mark_of_a_clipped_growth_rate() {
    let base = SensitivityPoint {
        started_rate: Some(0.1),
        ..point(0.1, 1.0, 40.0, 1.0)
    };
    let high = SensitivityPoint {
        started_rate: Some(0.3 * (1.0 - 1e-7)),
        ..point(0.3, 1.2, 40.0, 1.0)
    };
    let individual = [base, high];
    let view = SensitivityView {
        option_name: "growth_rate",
        reference_id: "base",
        value_source: "declared",
        reference: base,
        individual: &individual,
        others: &[],
    };
    let plot = batch_sensitivity_svg(
        &view,
        &BatchMeasureScale::default(),
        &BatchViewOptions::default(),
    )
    .unwrap();
    let svg = parsed(&plot.svg);
    assert!(svg.contains("(declared, before clipping)</text>"));
    assert!(svg.contains("clipped rate"));
}

/// The logarithmic axes of the final-value view and of the sensitivity view hold two values whose
/// ratio `1e400` exceeds the `f64` range: the last measures `1e-200` and `1e200` of the runs `a`
/// and `b`, and the option values `1e-200` (reference) and `1e200` (individual run). The widened
/// limits (about `1e-240` to `1e240`, and `1e-224` to `1e224`) exist, so every circle marker of the
/// measure panel (2) and of the top sensitivity panel (2 grey and 2 blue) lies inside its panel.
///
/// Regression: the margin factor `(high / low)^m` overflowed to infinity, so the axis took the
/// default range `0.001` to `0.01`, and the markers lay outside the panel although they counted as
/// plotted.
#[test]
fn logarithmic_axes_hold_values_whose_ratio_overflows() {
    let histories = [history(&[1e-200]), history(&[1e200])];
    let views = batch_comparison_svgs(
        &batch(&["a", "b"], &histories),
        None,
        &BatchMeasureScale::default(),
        &BatchViewOptions::default(),
    )
    .unwrap();
    let final_view = views
        .iter()
        .find(|view| view.name == "PerformanceComparisonFinal")
        .unwrap();
    assert_eq!(circles_inside(parsed(&final_view.plot.svg), 0), 2);

    let reference = point(1e-200, 1.0, 40.0, 1.0);
    let individual = [reference, point(1e200, 2.0, 40.0, 1.0)];
    let view = SensitivityView {
        option_name: "gain",
        reference_id: "base",
        value_source: "declared",
        reference,
        individual: &individual,
        others: &[],
    };
    let plot = batch_sensitivity_svg(
        &view,
        &BatchMeasureScale::default(),
        &BatchViewOptions::default(),
    )
    .unwrap();
    assert_eq!(circles_inside(parsed(&plot.svg), 0), 4);
}

/// The logarithmic measure axes of the evaluation view hold values above the largest `f64`
/// divided by 1.3, the padding factor of their upper limit. (1) Main axis: run `a` has the
/// measures `1` and `1.5e308`, run `b` the measures `1` and `1`; the last values span more than a
/// factor of 100, so the axis is logarithmic, and both circle markers of `a` lie inside the
/// measure panel. (2) Upper panel of an axis break: run `a` starts with `1e300` and `1.5e308`,
/// then has eight measures `1`; run `b` has ten measures `1`. The two start values lie above the
/// break and more than a factor of 10 apart, so the upper panel is logarithmic, and both of their
/// circle markers lie inside it.
///
/// Regression: the upper limit `largest * 1.3` overflowed to infinity, so the axis took a default
/// range of one decade above its lower limit, and the largest value lay outside the panel although
/// it counted as plotted.
#[test]
fn history_log_axes_hold_values_near_the_largest_f64() {
    let evaluation_view = |histories: &[SsoRunHistory]| {
        batch_comparison_svgs(
            &batch(&["a", "b"], histories),
            None,
            &BatchMeasureScale::default(),
            &BatchViewOptions::default(),
        )
        .unwrap()
        .remove(0)
        .plot
        .svg
    };
    let main = evaluation_view(&[history(&[1.0, 1.5e308]), history(&[1.0, 1.0])]);
    assert_eq!(circles_inside(parsed(&main), 0), 2, "main panel");

    let mut peaks = vec![1.0; 10];
    peaks[..2].copy_from_slice(&[1e300, 1.5e308]);
    let strip = evaluation_view(&[history(&peaks), history(&[1.0; 10])]);
    assert!(strip.contains("axis break: values above"));
    assert_eq!(circles_inside(parsed(&strip), 0), 2, "upper panel");
}

/// `export_component` equals DesignOptPy `_export_component` on every case of
/// `G040-export-component.json`: spaces, dots, slashes, Windows device names in both letter
/// cases, the empty name, `ß`, kept characters, and a long name shortened with its SHA-256 digest.
/// Texts compare exactly.
///
/// Regression: export folders that differ from DesignOptPy.
#[test]
fn export_component_matches_the_reference_vector() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G040-export-component.json");
    let vector: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in vector["cases"].as_array().unwrap() {
        let name = case["inputs"]["name"].as_str().unwrap();
        assert_eq!(
            export_component(name),
            case["expected"]["component"].as_str().unwrap(),
            "{}",
            case["name"]
        );
    }
}
