//! Batch comparison and sensitivity figures and the export folder names.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::batch::{
    BatchFigureRun, BatchMeasureScale, BatchViewOptions, SensitivityPoint, SensitivityView,
    batch_comparison_svgs, batch_sensitivity_svg, export_component,
};
use designopt_plotting::{DesignOptError, SsoPhase, SsoRunHistory, SsoRunKind};
use serde_json::Value;
use std::path::Path;

#[path = "support/svg_elements.rs"]
mod svg_elements;

/// Return a one-iteration box history with the given total evaluations, purity, and measure.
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

/// Return a box history with the given measures, 10 evaluations per iteration, and purity 1.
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

/// Count the filled circle markers whose center lies inside the data rectangle of panel `index`.
fn circles_inside(svg: &str, index: usize) -> usize {
    // A marker outside the rectangle is hidden or clipped; rings have no fill. The 0.01-pixel
    // margin covers rounding.
    let number = |tag: &str, name: &str| -> f64 {
        let value = tag.split(&format!(" {name}=\"")).nth(1).expect(name);
        value.split('"').next().unwrap().parse().expect(name)
    };
    let clip = svg
        .split(&format!("<clipPath id=\"panel-{index}\"><rect"))
        .nth(1)
        .expect("clip rectangle");
    let [x, y, width, height] = ["x", "y", "width", "height"].map(|name| number(clip, name));
    svg.split("<circle")
        .skip(1)
        .map(|tag| tag.split('>').next().unwrap())
        .filter(|tag| !tag.contains("fill=\"none\""))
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

/// Comparison views name every run as typed and leave out the cost view when all costs are equal.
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

/// Two exactly tied runs are both marked as non-dominated.
#[test]
fn tied_runs_are_both_non_dominated() {
    // Runs a and b tie in cost and measure.
    // With more than six runs, only the non-dominated runs keep a color.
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

#[test]
fn cost_view_names_the_ringed_run_when_its_ring_encloses_a_dominated_run() {
    // Run b lies just below run a at the same cost, inside the ring of a; run c is far away.
    let ids = ["a", "b", "c"];
    let runs = [
        one_iteration(10, 1.0, 2.0),
        one_iteration(10, 1.0, 1.995),
        one_iteration(20, 1.0, 1.0),
    ];
    let views = batch_comparison_svgs(
        &batch(&ids, &runs),
        None,
        &BatchMeasureScale::default(),
        &BatchViewOptions::default(),
    )
    .unwrap();
    let svg = parsed(&views[1].plot.svg);
    assert!(svg.contains(">a (non-dominated)</text>"));
    assert!(!svg.contains(">b (non-dominated)</text>"));
    assert!(!svg.contains(">c (non-dominated)</text>"));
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

/// The sensitivity view draws the three roles, names the value source, and skips an infinite total.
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

/// A run under the reference marker is counted under its name, with its fill when it differs.
#[test]
fn hidden_runs_state_their_count_and_their_other_fill() {
    let reference = point(1.0, 2.0, 40.0, 1.0);
    let individual = [reference, point(2.0, 2.5, 50.0, 1.0)];
    // Same total as the reference, and a purity just below it: under the diamond in both panels.
    let others = [point(1.0, 3.0, 40.0, 0.999)];
    let view = SensitivityView {
        option_name: "gain",
        reference_id: "base",
        value_source: "executed",
        reference,
        individual: &individual,
        others: &others,
    };
    let plot = batch_sensitivity_svg(
        &view,
        &BatchMeasureScale::default(),
        &BatchViewOptions::default(),
    )
    .unwrap();
    let svg = parsed(&plot.svg);
    assert!(
        svg.contains("1 hidden under base (1 open)</text>"),
        "evaluations count"
    );
    assert!(
        svg.contains("1 hidden under base: 0.999 (1 open)</text>"),
        "purity count"
    );
    assert!(svg.contains("(k open): k of the hidden runs have a last sample purity below 1"));
}

/// One tolerance decides both the line and the mark of a clipped growth rate.
#[test]
fn one_tolerance_decides_the_line_and_the_mark_of_a_clipped_growth_rate() {
    let base = SensitivityPoint {
        started_rate: Some(0.1),
        ..point(0.1, 1.0, 40.0, 1.0)
    };
    let high = SensitivityPoint {
        // The started rate differs from the option value 0.3 only within the clipping tolerance.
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

/// Logarithmic axes hold two values whose ratio `1e400` exceeds the `f64` range.
#[test]
fn logarithmic_axes_hold_values_whose_ratio_overflows() {
    // The axis margin factor (high / low)^m overflowed and gave the default range 0.001 to 0.01.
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

/// Logarithmic measure axes hold values above `f64::MAX / 1.3`, 1.3 being the upper padding factor.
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
    // The last values span more than a factor of 100, so the main axis is logarithmic.
    let main = evaluation_view(&[history(&[1.0, 1.5e308]), history(&[1.0, 1.0])]);
    assert_eq!(circles_inside(parsed(&main), 0), 2, "main panel");

    // The two start values lie above the break, a factor of 10 apart: a logarithmic upper panel.
    let mut peaks = vec![1.0; 10];
    peaks[..2].copy_from_slice(&[1e300, 1.5e308]);
    let strip = evaluation_view(&[history(&peaks), history(&[1.0; 10])]);
    assert!(strip.contains("axis break: values above"));
    assert_eq!(circles_inside(parsed(&strip), 0), 2, "upper panel");
}

/// `export_component` matches DesignOptPy `_export_component` on every reference case.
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

/// Cost-view labels keep a gap from each ring of the front runs they name.
#[test]
fn cost_view_names_keep_clear_of_the_front_rings() {
    let ids = ["a", "b", "c"];
    // First, runs a and c are ringed apart. Second, runs a and b are ringed and close enough to
    // share one stacked label, one name per line, although their centers differ.
    let scenarios = [
        (
            [
                one_iteration(12, 1.0, 1.2),
                one_iteration(15, 1.0, 1.0),
                one_iteration(9, 1.0, 1.0),
            ],
            vec![("a", 5.0), ("c", 5.0)],
        ),
        (
            [
                one_iteration(9, 1.0, 1.5),
                one_iteration(10, 1.0, 1.505),
                one_iteration(100, 1.0, 1.0),
            ],
            vec![("a", 5.0), ("b", 5.0)],
        ),
    ];
    for (runs, labels) in &scenarios {
        let views = batch_comparison_svgs(
            &batch(&ids, runs),
            None,
            &BatchMeasureScale::default(),
            &BatchViewOptions::default(),
        )
        .unwrap();
        let elements = svg_elements::elements(&views[1].plot.svg);
        // The legend key copies the ring, so only the rings inside the panel rectangle count.
        let clip = elements
            .iter()
            .position(|e| e.name == "clipPath")
            .expect("panel clip path");
        let panel = elements
            .iter()
            .find(|e| e.parent == Some(clip) && e.name == "rect")
            .expect("panel rectangle");
        let (x0, y0) = (panel.number("x"), panel.number("y"));
        let (x1, y1) = (x0 + panel.number("width"), y0 + panel.number("height"));
        let rings: Vec<(f64, f64)> = elements
            .iter()
            .filter(|e| {
                e.name == "circle"
                    && (e.number("r") - 8.0).abs() < 0.01
                    && e.attributes.get("fill").is_some_and(|fill| fill == "none")
            })
            .map(|e| (e.number("cx"), e.number("cy")))
            .filter(|&(cx, cy)| (x0..=x1).contains(&cx) && (y0..=y1).contains(&cy))
            .collect();
        assert_eq!(rings.len(), 2, "two rings");
        for &(name, width) in labels {
            let text = elements
                .iter()
                .find(|e| e.name == "text" && e.markup == *name)
                .expect(name);
            // The box of one letter at 12 pixels: `width` pixels wide (5 for a small letter, 8
            // for a capital), 9 above and 3 below the baseline, on the side that the anchor sets.
            let (x, y) = (text.number("x"), text.number("y"));
            let (left, right) = match text.attributes.get("text-anchor").map(String::as_str) {
                Some("end") => (x - width, x),
                Some("middle") => (x - 0.5 * width, x + 0.5 * width),
                _ => (x, x + width),
            };
            let gap = rings
                .iter()
                .map(|&(cx, cy)| {
                    let gx = (left - cx).max(cx - right).max(0.0);
                    let gy = (y - 9.0 - cy).max(cy - (y + 3.0)).max(0.0);
                    gx.hypot(gy)
                })
                .fold(f64::INFINITY, f64::min);
            // Ring radius 8 plus half its 1.2-pixel stroke, then a gap of at least 2.5 pixels.
            assert!(gap >= 8.6 + 2.5, "{name}: {gap}");
        }
    }
}

/// The line key of the small other-run markers draws one glyph on its line.
#[test]
fn other_runs_key_draws_one_glyph() {
    let ids = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let histories: Vec<SsoRunHistory> = (0..8)
        .map(|i| {
            history(&[
                10.0 + i as f64,
                6.0 + 0.5 * i as f64,
                4.0,
                3.0 + 0.2 * i as f64,
            ])
        })
        .collect();
    let views = batch_comparison_svgs(
        &batch(&ids, &histories),
        None,
        &BatchMeasureScale::default(),
        &BatchViewOptions::default(),
    )
    .unwrap();
    let view = views
        .iter()
        .find(|view| view.name.ends_with("Evaluations"))
        .unwrap();
    let elements = svg_elements::elements(&view.plot.svg);
    let text = elements
        .iter()
        .position(|e| e.name == "text" && e.markup.starts_with("other runs ("))
        .unwrap();
    // The key is the line and its glyphs just before the entry text.
    let glyphs = elements[..text]
        .iter()
        .rev()
        .take_while(|e| e.name != "path")
        .filter(|e| e.name == "circle")
        .count();
    assert_eq!(glyphs, 1);
}
