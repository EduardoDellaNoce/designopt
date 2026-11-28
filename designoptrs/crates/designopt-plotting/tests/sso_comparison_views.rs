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

/// Return a five-iteration history (three exploration, two consolidation iterations) with the
/// given measures, purity, and sample counts; the normalized measure is a quarter of the measure
/// after trimming.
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

/// Return the runs of a comparison: two box runs and one component run. With `varying`, box run
/// 1 changes its sample count between iterations; otherwise every run has 20 samples in every
/// iteration. Box run 2 ends at purity 0.95 and has a measure ratio of 7/3 above the break of 2.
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

/// With sample counts that vary between iterations, the comparison gives all nine views in the
/// documented order. Fixture: [`runs`] with `varying`.
///
/// Regression: a lost or reordered view.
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

/// When every run keeps 20 samples in every iteration, the flat sample views are left out and
/// the time view names the count. Fixture: [`runs`] without `varying`.
///
/// Regression: flat duplicate views.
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

/// No run is an input error; runs without iterations give no figure, after the style
/// validation, which still rejects an invalid dash pattern.
///
/// Regression: an empty figure set reported as success, empty figures drawn from runs without
/// iterations, or validation skipped for such runs.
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

/// A logarithmic measure axis starts below the smallest positive value, so a run whose history
/// starts at zero keeps its positive values on the axis. Fixture: two box runs with the measures
/// `[0, 1e-6, 1e-6, 1e-6, 1e-6]` and `1e-2` in every iteration; their last values lie four
/// decades apart, which selects the logarithmic scale.
///
/// Regression: the zero entry moved the lower limit to the default 1e-3, so the 1e-6 values fell
/// below the axis and no tick reached them.
#[test]
fn log_measure_axis_keeps_the_positive_values_of_a_zero_start() {
    let wrap = |measure: [f64; 5]| SsoComparisonRun {
        history: run(SsoRunKind::Box, measure, measure, [1.0; 5], [20; 5]),
        ..SsoComparisonRun::default()
    };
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

/// The grey band of the other method follows only the drawn segments of its runs: a run without
/// two neighboring values adds nothing, and an iteration that no run of the other method records
/// splits the band. Fixture: four box runs with the measures `[2.0, 2.2, 2.4, 2.3, 2.2]` shifted
/// by 0.1 per run (five runs split the views into method blocks), and one or two component runs
/// with unavailable (NaN) measures.
///
/// Regression: the band joined values across unavailable entries, so it showed a range where no
/// component line exists.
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
            .matches("fill=\"#bdbdbd\" fill-opacity=\"0.35\"")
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

/// Return the value of the attribute `name` in one SVG element, such as `y` in `<text y="8.50">`,
/// or `None` when the element lacks it.
fn attribute(element: &str, name: &str) -> Option<f64> {
    let start = element.find(&format!(" {name}=\""))? + name.len() + 3;
    let end = start + element[start..].find('"')?;
    element[start..end].parse().ok()
}

/// Every end name stays inside the saved image when many runs end close together: the name stack
/// is bounded to its panel. The check reads every run name with its own font size (the end names
/// and the legend entries); a name occupies one font size above its baseline and a quarter font
/// size below it (the ascent and descent of the sans-serif face). Fixture: eight box runs
/// `run1` to `run8` with the measures `[20, 18, 17, 17.5, 17.5]` before and after trimming, unit
/// purity, and default options.
///
/// Regression: the names were spread only upward from their line ends, so in the fitted
/// 640 x 396 frame the stack passed the top of the image.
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
                y - size >= 0.0 && y + 0.25 * size <= height,
                "{}: a run name at y = {y} leaves the {height}-pixel image",
                view.name
            );
        }
    }
}

/// Return the box `[left, top, right, bottom]` in pixels of a text of `chars` characters with its
/// baseline at `(x, y)` in `size`-pixel type, anchored at its start or, with `middle`, at its
/// middle: 0.6 font sizes per character, one font size above the baseline, and a quarter font size
/// below it.
fn text_box(x: f64, y: f64, chars: usize, size: f64, middle: bool) -> [f64; 4] {
    let width = 0.6 * size * chars as f64;
    let left = if middle { x - width / 2.0 } else { x };
    [left, y - size, left + width, y + 0.25 * size]
}

/// In a view that keeps its row heights, a row grows to the height of its end-name stack: no end
/// name overlaps an iteration tick label, and every name stays inside the saved image. Text boxes
/// come from [`text_box`]. Fixture: eight box runs `run1` to `run8` over 100 exploration
/// iterations with unit purity, 20 evaluations per iteration, and the measures `[0.1, 1, ..., 1]`
/// before and after trimming, in a single column, so `MeasureRatioPurity` has an axis-break strip
/// and three rows.
///
/// Regression: the three-row view kept its 85-pixel purity row for a 113-pixel stack, so the name
/// `run1 (box)` overlapped the tick label 100.
#[test]
fn end_names_clear_the_tick_labels_of_a_three_row_view() {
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
    let svg = &views
        .iter()
        .find(|view| view.name == "MeasureRatioPurity")
        .unwrap()
        .plot
        .svg;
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

/// `ComparisonFinal` names every run and writes "unavailable" for a run without a normalized
/// measure. Fixture: [`runs`] with box run 2 lacking its normalized measure.
///
/// Regression: a run missing from the end-value table.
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

/// The view names of both count cases, the axis-break caption of `Measure`, the edge-arrow note
/// and value of `MeasureRatioPurity`, the samples note, and the `ComparisonFinal` row texts equal
/// those of DesignOptPy (`G016-comparison-views.json`). Names and texts compare exactly; the
/// break and final values enter through their texts (three significant digits).
///
/// Regression: a different break value, skip decision, or final value than DesignOptPy.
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
