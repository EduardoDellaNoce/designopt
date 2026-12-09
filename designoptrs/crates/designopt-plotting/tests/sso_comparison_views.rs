//! Behavior tests of the SSO comparison views: view set, skip rules, empty input, final rows,
//! and agreement with the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::FigureColumn;
use designopt_plotting::{
    DesignOptError, SsoComparisonOptions, SsoComparisonRun, SsoPhase, SsoRunHistory, SsoRunKind,
    sso_comparison_views,
};
use serde_json::Value;
use std::path::Path;

#[path = "support/svg_elements.rs"]
mod svg_elements;

/// Return a five-iteration history, three exploration and two consolidation, with the given series.
fn run(
    kind: SsoRunKind,
    before: [f64; 5],
    after: [f64; 5],
    purity: [f64; 5],
    evaluations: [usize; 5],
) -> SsoRunHistory {
    let cumulative = evaluations
        .iter()
        .scan(0, |sum, e| {
            *sum += e;
            Some(*sum)
        })
        .collect();
    SsoRunHistory {
        kind,
        phase: [0, 0, 0, 1, 1]
            .map(|p| {
                if p == 0 {
                    SsoPhase::Exploration
                } else {
                    SsoPhase::Consolidation
                }
            })
            .to_vec(),
        evaluations: evaluations.to_vec(),
        cumulative_evaluations: cumulative,
        purity: purity.to_vec(),
        measure_before_trim: before.to_vec(),
        normalized_measure: Some(after.iter().map(|v| v / 4.0).collect()),
        measure_after_trim: after.to_vec(),
        growth_rate: vec![0.1, 0.12, 0.1, f64::NAN, f64::NAN],
        cumulative_time: vec![0.1, 0.2, 0.3, 0.4, 0.5],
        ..SsoRunHistory::default()
    }
}

/// Return two box runs and one component run; `varying` changes the sample counts of box run 1.
fn runs(varying: bool) -> (Vec<SsoComparisonRun>, Vec<SsoComparisonRun>) {
    let shared_before = [100.0, 2.0, 2.4, 1.6, 1.5];
    let shared_after = [1.0, 1.5, 1.8, 1.5, 1.5];
    let shared_purity = [0.5, 0.6, 0.75, 0.9, 1.0];
    let first_counts = if varying {
        [20, 30, 20, 25, 20]
    } else {
        [20; 5]
    };
    let wrap = |history| SsoComparisonRun {
        history,
        ..SsoComparisonRun::default()
    };
    (
        vec![
            // Box run 2 ends at purity 0.95 with a measure ratio of 7/3, above the break of 2.
            wrap(run(
                SsoRunKind::Box,
                shared_before,
                shared_after,
                shared_purity,
                first_counts,
            )),
            wrap(run(
                SsoRunKind::Box,
                [80.0, 3.0, 7.0, 2.0, 1.9],
                [1.2, 1.6, 1.9, 1.8, 1.8],
                [0.4, 0.55, 0.7, 0.85, 0.95],
                [20; 5],
            )),
        ],
        vec![wrap(run(
            SsoRunKind::Component,
            shared_before,
            shared_after,
            shared_purity,
            [20; 5],
        ))],
    )
}

/// Return the view names of a comparison with default options.
fn names(box_runs: &[SsoComparisonRun], component_runs: &[SsoComparisonRun]) -> Vec<String> {
    sso_comparison_views(box_runs, component_runs, &SsoComparisonOptions::default())
        .unwrap()
        .into_iter()
        .map(|view| view.name)
        .collect()
}

/// Sample counts that vary give all nine comparison views in the documented order.
#[test]
fn comparison_gives_nine_views_when_counts_vary() {
    let (boxes, components) = runs(true);
    assert_eq!(
        names(&boxes, &components),
        [
            "Measure",
            "NormalizedMeasure",
            "GrowthRate",
            "NumberSamples",
            "TotalTime",
            "MeasureRatioPurity",
            "PurityNormalizedMeasure",
            "EvaluationsPurityNormalizedMeasure",
            "ComparisonFinal",
        ]
    );
}

/// Constant sample counts drop the flat sample views, and the time view names the count.
#[test]
fn constant_counts_drop_the_flat_views() {
    let (boxes, components) = runs(false);
    let views =
        sso_comparison_views(&boxes, &components, &SsoComparisonOptions::default()).unwrap();
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "Measure",
            "NormalizedMeasure",
            "GrowthRate",
            "TotalTime",
            "MeasureRatioPurity",
            "PurityNormalizedMeasure",
            "ComparisonFinal",
        ]
    );
    let time = &views
        .iter()
        .find(|v| v.name == "TotalTime")
        .unwrap()
        .plot
        .svg;
    assert!(time.contains("all runs: 20 samples in every iteration"));
}

/// No run is an input error, and runs without iterations give no figure after style validation.
#[test]
fn comparison_without_evidence_draws_no_figure() {
    let options = SsoComparisonOptions::default();
    let none = sso_comparison_views(&[], &[], &options).unwrap_err();
    assert!(
        matches!(&none, DesignOptError::InvalidInput(message) if message == "at least one box or component result is required"),
        "{none}"
    );
    let empty = SsoComparisonRun::default();
    assert!(
        sso_comparison_views(std::slice::from_ref(&empty), &[], &options)
            .unwrap()
            .is_empty()
    );
    let invalid = SsoComparisonRun {
        line_dash: Some(vec![f64::NAN]),
        ..SsoComparisonRun::default()
    };
    assert!(matches!(
        sso_comparison_views(&[invalid], &[], &options),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Return the SVG of one view of a comparison with default options.
fn view_svg(
    box_runs: &[SsoComparisonRun],
    component_runs: &[SsoComparisonRun],
    name: &str,
) -> String {
    sso_comparison_views(box_runs, component_runs, &SsoComparisonOptions::default())
        .unwrap()
        .into_iter()
        .find(|view| view.name == name)
        .unwrap()
        .plot
        .svg
}

/// A logarithmic measure axis keeps the positive values of a run that starts at zero.
#[test]
fn log_measure_axis_keeps_the_positive_values_of_a_zero_start() {
    let wrap = |measure: [f64; 5]| SsoComparisonRun {
        history: run(SsoRunKind::Box, measure, measure, [1.0; 5], [20; 5]),
        ..SsoComparisonRun::default()
    };
    // The last values lie four decades apart, which selects the logarithmic scale.
    let svg = view_svg(
        &[wrap([0.0, 1e-6, 1e-6, 1e-6, 1e-6]), wrap([1e-2; 5])],
        &[],
        "Measure",
    );
    assert!(
        svg.contains(">\u{2212}6</tspan>"),
        "the axis lacks the tick 10^-6"
    );
}

/// The grey band of the other method leaves iterations without drawn segments open.
#[test]
fn method_band_leaves_unavailable_iterations_open() {
    let wrap = |kind: SsoRunKind, measure: [f64; 5]| SsoComparisonRun {
        history: run(kind, measure, measure, [1.0; 5], [20; 5]),
        ..SsoComparisonRun::default()
    };
    let boxes: Vec<SsoComparisonRun> = (0..4)
        .map(|i| {
            let shift = 0.1 * f64::from(i);
            wrap(
                SsoRunKind::Box,
                [2.0, 2.2, 2.4, 2.3, 2.2].map(|v| v + shift),
            )
        })
        .collect();
    let bands = |components: &[SsoComparisonRun]| {
        view_svg(&boxes, components, "Measure")
            .matches("fill=\"#bdbdbd\" fill-opacity=\"0.55\"")
            .count()
    };
    // No drawn component segment: only the component block shows the band of the box runs.
    let isolated = wrap(SsoRunKind::Component, [1.0, f64::NAN, 2.0, f64::NAN, 1.5]);
    assert_eq!(bands(&[isolated]), 1);
    // Both component runs lack iteration 3: the box block shows two band pieces.
    let gapped = [
        wrap(SsoRunKind::Component, [1.0, 1.2, f64::NAN, 1.4, 1.5]),
        wrap(SsoRunKind::Component, [1.1, 1.3, f64::NAN, 1.6, 1.7]),
    ];
    assert_eq!(bands(&gapped), 3);
}

/// Return the value of attribute `name` in one SVG element, or `None` when it is missing.
fn attribute(element: &str, name: &str) -> Option<f64> {
    let start = element.find(&format!(" {name}=\""))? + name.len() + 3;
    let end = start + element[start..].find('"')?;
    element[start..end].parse().ok()
}

/// End names stay inside the saved image when many runs end close together.
#[test]
fn end_names_stay_inside_the_image() {
    let measure = [20.0, 18.0, 17.0, 17.5, 17.5];
    let runs: Vec<SsoComparisonRun> = (1..=8)
        .map(|i| SsoComparisonRun {
            history: run(SsoRunKind::Box, measure, measure, [1.0; 5], [20; 5]),
            label: Some(format!("run{i}")),
            ..SsoComparisonRun::default()
        })
        .collect();
    let views = sso_comparison_views(&runs, &[], &SsoComparisonOptions::default()).unwrap();
    for view in &views {
        let svg = &view.plot.svg;
        let height = attribute(&svg[..svg.find('>').unwrap()], "height").unwrap();
        for piece in svg.split("<text ").skip(1) {
            let (element, rest) = piece.split_once('>').unwrap();
            let (Some(y), Some(size)) = (attribute(element, "y"), attribute(element, "font-size"))
            else {
                continue;
            };
            if !rest.starts_with("run") {
                continue;
            }
            assert!(
                // A name takes one font size above its baseline and a quarter below it.
                y - size >= 0.0 && y + 0.25 * size <= height,
                "{}: a run name at y = {y} leaves the {height}-pixel image",
                view.name
            );
        }
    }
}

/// Return the box `[left, top, right, bottom]` of a text at 0.6 font sizes per character.
fn text_box(x: f64, y: f64, chars: usize, size: f64, middle: bool) -> [f64; 4] {
    let width = 0.6 * size * chars as f64;
    let left = if middle { x - width / 2.0 } else { x };
    [left, y - size, left + width, y + 0.25 * size]
}

/// Return the SVG of a single-column `MeasureRatioPurity` view of eight equal runs whose first
/// measure ratio is far below the others, so the view has an axis-break strip and three rows.
fn three_row_ratio_view() -> String {
    let n = 100;
    let mut measure = vec![1.0; n];
    measure[0] = 0.1;
    let history = SsoRunHistory {
        kind: SsoRunKind::Box,
        phase: vec![SsoPhase::Exploration; n],
        evaluations: vec![20; n],
        cumulative_evaluations: (1..=n).map(|k| 20 * k).collect(),
        purity: vec![1.0; n],
        measure_before_trim: measure.clone(),
        normalized_measure: Some(measure.iter().map(|v| v / 4.0).collect()),
        measure_after_trim: measure,
        growth_rate: vec![0.1; n],
        cumulative_time: (1..=n).map(|k| 0.1 * k as f64).collect(),
        ..SsoRunHistory::default()
    };
    let runs: Vec<SsoComparisonRun> = (1..=8)
        .map(|i| SsoComparisonRun {
            history: history.clone(),
            label: Some(format!("run{i}")),
            ..SsoComparisonRun::default()
        })
        .collect();
    let options = SsoComparisonOptions {
        column: FigureColumn::Single,
        ..SsoComparisonOptions::default()
    };
    let views = sso_comparison_views(&runs, &[], &options).unwrap();
    views
        .into_iter()
        .find(|view| view.name == "MeasureRatioPurity")
        .unwrap()
        .plot
        .svg
}

/// A row grows to its end-name stack, so no end name overlaps a tick label or leaves the image.
#[test]
fn end_names_clear_the_tick_labels_of_a_three_row_view() {
    let svg = &three_row_ratio_view();
    let height = attribute(&svg[..svg.find('>').unwrap()], "height").unwrap();
    // The tick labels take the font size of the text group.
    let group = &svg[svg.find("<g font-family=").unwrap()..];
    let tick_size = attribute(&group[..group.find('>').unwrap()], "font-size").unwrap();
    let (mut names, mut ticks) = (Vec::new(), Vec::new());
    for piece in svg.split("<text ").skip(1) {
        let (element, rest) = piece.split_once('>').unwrap();
        // A space before the first attribute, as before every other one.
        let element = &format!(" {element}");
        let content = &rest[..rest.find("</text>").unwrap()];
        let (Some(x), Some(y)) = (attribute(element, "x"), attribute(element, "y")) else {
            continue;
        };
        let halo = element.contains(" stroke=\"#ffffff\"");
        match attribute(element, "font-size") {
            Some(size) if halo && content.starts_with("run") => {
                names.push((y, text_box(x, y, content.chars().count(), size, false)));
            }
            None if element.contains("text-anchor=\"middle\"")
                && content.chars().all(|c| c.is_ascii_digit()) =>
            {
                ticks.push(text_box(x, y, content.len(), tick_size, true));
            }
            _ => {}
        }
    }
    assert_eq!(names.len(), 8, "the purity panel names every run");
    assert!(!ticks.is_empty(), "the view has iteration tick labels");
    for (y, name) in &names {
        assert!(
            name[1] >= 0.0 && name[3] <= height,
            "a run name at y = {y} leaves the {height}-pixel image"
        );
        for tick in &ticks {
            let apart = name[2] <= tick[0]
                || tick[2] <= name[0]
                || name[3] <= tick[1]
                || tick[3] <= name[1];
            assert!(
                apart,
                "the run name at y = {y} overlaps a tick label at {tick:?}"
            );
        }
    }
}

/// The measure-ratio label of a broken axis is centered on the strip and the main panel together.
#[test]
fn broken_axis_label_spans_the_strip_and_the_main_panel() {
    let svg = three_row_ratio_view();
    // Return `[top, bottom]` of the clip rectangle of panel `index`.
    let panel = |index: usize| {
        let start = svg
            .find(&format!("<clipPath id=\"panel-{index}\"><rect "))
            .unwrap();
        let rect = &svg[start..start + svg[start..].find("/>").unwrap()];
        let top = attribute(rect, "y").unwrap();
        [top, top + attribute(rect, "height").unwrap()]
    };
    let (strip, main) = (panel(0), panel(1));
    let label = svg.find(" rotate(-90)\" text-anchor=\"middle\"").unwrap();
    let translate = &svg[svg[..label].rfind("translate(").unwrap() + 10..label - 1];
    let y: f64 = translate.split_once(',').unwrap().1.parse().unwrap();
    assert!(
        svg[label..]
            .split_once('>')
            .unwrap()
            .1
            .starts_with("measure ratio")
    );
    assert!(
        (y - 0.5 * (strip[0] + main[1])).abs() < 0.1,
        "label at {y}, panels {strip:?} {main:?}"
    );
}

/// `ComparisonFinal` names every run and writes "unavailable" for a missing normalized measure.
#[test]
fn final_rows_name_every_run() {
    let (mut boxes, components) = runs(true);
    boxes[1].history.normalized_measure = None;
    let views =
        sso_comparison_views(&boxes, &components, &SsoComparisonOptions::default()).unwrap();
    let last = views.last().unwrap();
    assert_eq!(last.name, "ComparisonFinal");
    for label in ["box 1", "box 2", "component 1", "unavailable"] {
        assert!(
            last.plot.svg.contains(label),
            "ComparisonFinal lacks {label}"
        );
    }
}

/// The view names, captions, notes, and final rows match DesignOptPy.
#[test]
fn comparison_views_match_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G016-comparison-views.json");
    let vectors: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let (boxes, components) = runs(case["varying"].as_bool().unwrap());
        let views =
            sso_comparison_views(&boxes, &components, &SsoComparisonOptions::default()).unwrap();
        let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
        let expected: Vec<&str> = case["views"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(names, expected);
        for (view, texts) in case["texts"].as_object().unwrap() {
            let svg = &views.iter().find(|v| v.name == *view).unwrap().plot.svg;
            for text in texts.as_array().unwrap() {
                let text = text.as_str().unwrap();
                assert!(svg.contains(text), "{view} lacks {text}");
            }
        }
    }
}

/// The legend glyphs of a comparison have the radius of the plotted path endpoints.
#[test]
fn comparison_keys_copy_the_endpoint_radius() {
    let (box_runs, component_runs) = runs(false);
    let views =
        sso_comparison_views(&box_runs, &component_runs, &SsoComparisonOptions::default()).unwrap();
    let view = views
        .iter()
        .find(|view| view.name == "PurityNormalizedMeasure")
        .unwrap();
    // The component runs draw circles: the legend key and the plotted endpoints.
    let radii: Vec<f64> = svg_elements::elements(&view.plot.svg)
        .iter()
        .filter(|e| e.name == "circle")
        .map(|circle| circle.number("r"))
        .collect();
    assert!(!radii.is_empty());
    assert!(
        radii.iter().all(|r| (r - radii[0]).abs() < 0.01),
        "{radii:?}"
    );
}
