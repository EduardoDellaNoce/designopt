//! Behavior tests of the single-run SSO view suite: view order, skip rules, target rule, texts,
//! input errors, and agreement with the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{FigureColumn, LINE_WIDTH, MARKER_SIZE, PIXELS_PER_POINT};
use designopt_plotting::{
    DesignOptError, GrowthTarget, SsoBoxBounds, SsoMetricOptions, SsoPhase, SsoRunHistory,
    SsoRunKind, SsoStage, StageTimeSeries, sso_metric_views,
};
use ndarray::{Array2, Axis, array};
use serde_json::Value;
use std::path::Path;

/// Box stage times per iteration: nine stages that sum to 0.08 s of each 0.1 s iteration.
const BOX_STAGES: [(SsoStage, f64); 9] = [
    (SsoStage::AdaptGrowthRate, 0.0008),
    (SsoStage::Grow, 0.0012),
    (SsoStage::Generate, 0.015),
    (SsoStage::Evaluate, 0.04),
    (SsoStage::Label, 0.004),
    (SsoStage::Count, 0.0025),
    (SsoStage::Measure, 0.006),
    (SsoStage::Trim, 0.01),
    (SsoStage::Convergence, 0.0005),
];

/// Stage times of the component fixture per iteration: the 13 component stages, summing to 0.08 s.
const COMPONENT_STAGES: [(SsoStage, f64); 13] = [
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
];

/// Return stage series with one constant value per iteration over five iterations.
fn stages(table: &[(SsoStage, f64)]) -> Vec<StageTimeSeries> {
    table
        .iter()
        .map(|&(stage, seconds)| StageTimeSeries {
            stage,
            seconds: vec![seconds; 5],
        })
        .collect()
}

/// Return the series of the box and component fixtures: five iterations of 20 samples.
fn shared(kind: SsoRunKind) -> SsoRunHistory {
    let after = vec![1.0, 1.5, 1.8, 1.5, 1.5];
    SsoRunHistory {
        kind,
        phase: vec![
            SsoPhase::Exploration,
            SsoPhase::Exploration,
            SsoPhase::Exploration,
            SsoPhase::Consolidation,
            SsoPhase::Consolidation,
        ],
        evaluations: vec![20; 5],
        cumulative_evaluations: vec![20, 40, 60, 80, 100],
        purity: vec![0.5, 0.6, 0.75, 0.9, 1.0],
        measure_before_trim: vec![100.0, 2.0, 2.4, 1.6, 1.5],
        normalized_measure: Some(after.iter().map(|v| v / 4.0).collect()),
        measure_after_trim: after,
        growth_rate: vec![0.1, 0.12, 0.1, f64::NAN, f64::NAN],
        cumulative_time: vec![0.1, 0.2, 0.3, 0.4, 0.5],
        final_measure: Some(1.5),
        number_good_designs: Some(vec![10, 12, 15, 18, 20]),
        number_acceptable_and_useful_designs: Some(vec![10, 12, 15, 18, 20]),
        time_elapsed_iteration: Some(vec![0.1; 5]),
        growth_target: GrowthTarget::Purity(0.7),
        ..SsoRunHistory::default()
    }
}

/// Return the box fixture: the shared series, two variables, and the nine box stages.
fn box_fixture() -> SsoRunHistory {
    let before = array![
        [0.5, 0.4],
        [0.6, 0.5],
        [0.65, 0.55],
        [0.55, 0.5],
        [0.5, 0.45]
    ];
    let after = array![
        [0.3, 0.3],
        [0.4, 0.35],
        [0.45, 0.4],
        [0.42, 0.38],
        [0.4, 0.36]
    ];
    let lower = |widths: &Array2<f64>| widths.mapv(|w| 0.5 - w / 2.0);
    let upper = |widths: &Array2<f64>| widths.mapv(|w| 0.5 + w / 2.0);
    SsoRunHistory {
        box_bounds: Some(SsoBoxBounds {
            lower_before: lower(&before),
            upper_before: upper(&before),
            lower_after: lower(&after),
            upper_after: upper(&after),
        }),
        normalized_interval_size_before_trim: Some(before),
        normalized_interval_size_after_trim: Some(after),
        stage_times: stages(&BOX_STAGES),
        ..shared(SsoRunKind::Box)
    }
}

/// Return the component fixture: the shared series, two components, 13 stages, and padding.
fn component_fixture() -> SsoRunHistory {
    let before = array![[60.0, 40.0], [1.2, 0.8], [1.4, 1.0], [0.9, 0.7], [0.8, 0.7]];
    let after = array![[0.6, 0.4], [0.9, 0.6], [1.0, 0.8], [0.8, 0.7], [0.8, 0.7]];
    SsoRunHistory {
        normalized_component_measure_before_trim: Some(before.mapv(|v| v / 2.0)),
        normalized_component_measure_after_trim: Some(after.mapv(|v| v / 2.0)),
        component_measure_before_trim: Some(before),
        component_measure_after_trim: Some(after),
        padding_ratio: Some(vec![0.0, 0.2, 0.1, 0.0, 0.0]),
        stage_times: stages(&COMPONENT_STAGES),
        ..shared(SsoRunKind::Component)
    }
}

/// Return the box fixture without item matrices, bounds, stage times, and iteration time.
fn sparse_fixture() -> SsoRunHistory {
    SsoRunHistory {
        normalized_interval_size_before_trim: None,
        normalized_interval_size_after_trim: None,
        box_bounds: None,
        stage_times: Vec::new(),
        time_elapsed_iteration: None,
        ..box_fixture()
    }
}

/// Return the view names of a history with default options.
fn names(history: &SsoRunHistory) -> Vec<String> {
    sso_metric_views(history, &SsoMetricOptions::default())
        .unwrap()
        .into_iter()
        .map(|view| view.name)
        .collect()
}

/// Return the text of an SVG view after parsing it as XML.
fn parsed(svg: &str) -> String {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Eof) => break,
            Ok(_) => {}
            Err(error) => panic!("view is not well-formed XML: {error}"),
        }
    }
    svg.to_string()
}

/// The box fixture gives the ten box views in the documented order, each a well-formed SVG.
#[test]
fn box_history_gives_the_views_in_order() {
    let views = sso_metric_views(&box_fixture(), &SsoMetricOptions::default()).unwrap();
    let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "TotalMeasure",
            "IntervalSizeNormalized",
            "IntervalBounds",
            "GrowthRate",
            "NumberLabelSamplePoints",
            "TotalMeasureRelativeChange",
            "NormalizedMeasureSample",
            "TimeElapsed",
            "CumulativeTimeElapsed",
            "TotalTimeElapsed",
        ]
    );
    for view in &views {
        parsed(&view.plot.svg);
        assert!(view.plot.plotted > 0, "{} draws nothing", view.name);
    }
}

/// A component run gives component measures and the padding view instead of the box views.
#[test]
fn component_history_gives_component_measures_and_padding() {
    assert_eq!(
        names(&component_fixture()),
        [
            "TotalMeasure",
            "ComponentMeasures",
            "GrowthRate",
            "NumberLabelSamplePoints",
            "TotalMeasureRelativeChange",
            "NormalizedMeasureSample",
            "PaddingRatio",
            "TimeElapsed",
            "CumulativeTimeElapsed",
            "TotalTimeElapsed",
        ]
    );
}

/// A dense padding area is split at an iteration without a recorded share.
#[test]
fn dense_padding_area_leaves_an_unavailable_share_open() {
    // More than 40 iterations draw the padding share as a step area.
    let n = 41;
    let mut padding = vec![0.5; n];
    padding[20] = f64::NAN;
    let history = SsoRunHistory {
        kind: SsoRunKind::Component,
        phase: vec![SsoPhase::Exploration; n],
        evaluations: vec![20; n],
        cumulative_evaluations: (1..=n).map(|k| 20 * k).collect(),
        purity: vec![0.8; n],
        measure_before_trim: vec![1.0; n],
        measure_after_trim: vec![1.0; n],
        growth_rate: vec![0.1; n],
        cumulative_time: (1..=n).map(|k| 0.1 * k as f64).collect(),
        padding_ratio: Some(padding),
        ..SsoRunHistory::default()
    };
    let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
    let svg = &views
        .iter()
        .find(|v| v.name == "PaddingRatio")
        .unwrap()
        .plot
        .svg;
    // The padding area is blue (#4477aa) at opacity 0.25: one piece on each side of the gap.
    assert_eq!(
        svg.matches("fill=\"#4477aa\" fill-opacity=\"0.25\"")
            .count(),
        2
    );
}

/// Views of optional series that a run did not record are left out.
#[test]
fn views_without_optional_series_are_left_out() {
    assert_eq!(
        names(&sparse_fixture()),
        [
            "TotalMeasure",
            "GrowthRate",
            "NumberLabelSamplePoints",
            "TotalMeasureRelativeChange",
            "NormalizedMeasureSample",
            "CumulativeTimeElapsed",
        ]
    );
}

/// The detail panels keep the original iteration numbers when markers overlap.
#[test]
fn crowded_path_shows_both_phases_in_iteration_order() {
    let history = SsoRunHistory {
        purity: vec![0.3, 0.79, 0.8, 0.99, 1.0],
        normalized_measure_before_trim: Some(vec![0.7, 0.31, 0.3, 0.12, 0.11]),
        ..sparse_fixture()
    };
    let path = sso_metric_views(&history, &SsoMetricOptions::default())
        .unwrap()
        .into_iter()
        .find(|view| view.name == "NormalizedMeasureSample")
        .unwrap()
        .plot;
    let svg = parsed(&path.svg);
    let (_, drawing) = svg.split_once("</title>").unwrap();
    let (_, details) = drawing.split_once("Exploration detail").unwrap();
    let (exploration, consolidation) = details.split_once("Consolidation detail").unwrap();
    for (panel, iterations) in [(exploration, 1..=3), (consolidation, 4..=5)] {
        for k in iterations {
            assert!(panel.contains(&format!(">{k}</text>")));
        }
    }
    assert_eq!(path.plotted, history.iterations());
}

/// A history without iterations gives no view.
#[test]
fn a_run_without_iterations_has_no_views() {
    let views = sso_metric_views(&SsoRunHistory::default(), &SsoMetricOptions::default()).unwrap();
    assert!(views.is_empty());
}

/// Return the `width` and `height` attributes of the root `<svg>` element of a view.
fn root_size(svg: &str) -> [u32; 2] {
    let root = &svg[..svg.find('>').expect("root element")];
    ["width", "height"].map(|name| {
        let start = root.find(&format!(" {name}=\"")).expect("size attribute") + name.len() + 3;
        root[start..start + root[start..].find('"').unwrap()]
            .parse()
            .unwrap()
    })
}

/// One- and two-row views fill the golden landscape frame; taller views grow.
#[test]
fn one_and_two_row_views_fill_the_golden_frame() {
    for view in sso_metric_views(&box_fixture(), &SsoMetricOptions::default()).unwrap() {
        let size = root_size(&view.plot.svg);
        if view.name == "TotalTimeElapsed" {
            assert!(size[0] == 640 && size[1] > 396, "{}: {size:?}", view.name);
        } else {
            assert_eq!(size, [640, 396], "{}", view.name);
        }
    }
    let single = SsoMetricOptions {
        column: FigureColumn::Single,
        ..Default::default()
    };
    for view in sso_metric_views(&box_fixture(), &single).unwrap() {
        let size = root_size(&view.plot.svg);
        assert!(size[0] == 340 && size[1] >= 210, "{}: {size:?}", view.name);
        if view.name == "TotalMeasure" {
            // One axes at least 0.565 times the width high, with its legend, cost axis, and
            // final-value title, takes the square-root-of-two portrait frame.
            assert_eq!(size, [340, 481]);
        }
    }
    // A third variable that repeats the first one.
    let three = |bounds: Array2<f64>| {
        let first = bounds.column(0).to_owned().insert_axis(Axis(1));
        ndarray::concatenate(Axis(1), &[bounds.view(), first.view()]).unwrap()
    };
    let mut history = box_fixture();
    let bounds = history.box_bounds.take().unwrap();
    history.box_bounds = Some(SsoBoxBounds {
        lower_before: three(bounds.lower_before),
        upper_before: three(bounds.upper_before),
        lower_after: three(bounds.lower_after),
        upper_after: three(bounds.upper_after),
    });
    let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
    let bounds_view = views.iter().find(|v| v.name == "IntervalBounds").unwrap();
    assert!(root_size(&bounds_view.plot.svg)[1] > 396);
}

/// Return the value of attribute `name` in one SVG element, or `None` when it is missing.
fn attribute(element: &str, name: &str) -> Option<f64> {
    let start = element.find(&format!(" {name}=\""))? + name.len() + 3;
    let end = start + element[start..].find('"')?;
    element[start..end].parse().ok()
}

/// The primary data line and marker take the size table, scaled by 0.8 in a single column.
#[test]
fn single_column_scales_data_lines_and_markers() {
    // The widest path stroke and the smallest circle (the data markers) of the measure view.
    let sizes = |column: FigureColumn| {
        let options = SsoMetricOptions {
            column,
            ..Default::default()
        };
        let views = sso_metric_views(&box_fixture(), &options).unwrap();
        let svg = &views
            .iter()
            .find(|v| v.name == "TotalMeasure")
            .unwrap()
            .plot
            .svg;
        let elements = |tag: &str, name: &str| -> Vec<f64> {
            svg.split(tag)
                .skip(1)
                .filter_map(|element| attribute(&element[..element.find('>').unwrap()], name))
                .collect()
        };
        let widest = elements("<path", "stroke-width")
            .into_iter()
            .fold(0.0, f64::max);
        let smallest = elements("<circle", "r")
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        [widest, smallest]
    };
    // A 1.5-point line and a 4.5-point marker diameter at 100 pixels per inch.
    let table = [
        LINE_WIDTH * PIXELS_PER_POINT,
        0.5 * MARKER_SIZE * PIXELS_PER_POINT,
    ];
    for (column, scale) in [(FigureColumn::Full, 1.0), (FigureColumn::Single, 0.8)] {
        for (drawn, size) in sizes(column).into_iter().zip(table) {
            assert!(
                (drawn - scale * size).abs() < 0.01,
                "{column:?}: {drawn} vs {size}"
            );
        }
    }
}

/// Enlarged markers keep 1 pixel of space to the markers of the previous and next iteration.
#[test]
fn enlarged_markers_keep_clear_of_neighbor_markers() {
    // Equal components: every marker of an earlier component lies under the marker of the next
    // one, at the same values in each iteration. Two components fill one panel; 13 components
    // split into three stacked panels.
    for (n, items) in [(30, 2), (25, 13)] {
        let history = SsoRunHistory {
            kind: SsoRunKind::Component,
            phase: vec![SsoPhase::Exploration; n],
            evaluations: vec![20; n],
            cumulative_evaluations: (1..=n).map(|k| 20 * k).collect(),
            purity: vec![0.5; n],
            measure_before_trim: vec![2.0; n],
            measure_after_trim: vec![1.0; n],
            growth_rate: vec![0.1; n],
            cumulative_time: (1..=n).map(|k| 0.1 * k as f64).collect(),
            component_measure_before_trim: Some(Array2::from_elem((n, items), 1.0)),
            component_measure_after_trim: Some(Array2::from_elem((n, items), 0.5)),
            ..SsoRunHistory::default()
        };
        let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
        let svg = &views
            .iter()
            .find(|v| v.name == "ComponentMeasures")
            .unwrap()
            .plot
            .svg;
        // Each circle: center and the radius of its outline with half its edge width. The
        // stacked panels share the coordinates of the root.
        let circles: Vec<[f64; 3]> = svg
            .split("<circle")
            .skip(1)
            .map(|element| {
                let element = &element[..element.find('>').unwrap()];
                let value = |name: &str| attribute(element, name).unwrap_or(0.0);
                [
                    value("cx"),
                    value("cy"),
                    value("r") + 0.5 * value("stroke-width"),
                ]
            })
            .collect();
        let mut checked = 0;
        for a in &circles {
            for b in &circles {
                // Markers of one iteration share a center line; nested markers lie there.
                if b[0] - a[0] > 1.0 {
                    checked += 1;
                    let gap = (b[0] - a[0]).hypot(b[1] - a[1]) - a[2] - b[2];
                    // The SVG states coordinates to 0.01 pixels.
                    assert!(
                        gap >= 0.98,
                        "{items} items: {a:?} and {b:?} are {gap} apart"
                    );
                }
            }
        }
        assert!(checked > 0);
    }
}

/// A tall line-end name stack names only the highest and lowest lines, inside the 396-pixel frame.
#[test]
fn tall_name_stack_names_only_the_extreme_lines() {
    let widths = Array2::from_shape_fn((5, 30), |(_, j)| 0.3 + 0.02 * j as f64);
    let history = SsoRunHistory {
        normalized_interval_size_before_trim: Some(widths.clone()),
        normalized_interval_size_after_trim: Some(widths),
        ..shared(SsoRunKind::Box)
    };
    let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
    let view = views
        .iter()
        .find(|v| v.name == "IntervalSizeNormalized")
        .unwrap();
    let svg = &view.plot.svg;
    let height = f64::from(root_size(svg)[1]);
    assert_eq!(height, 396.0);
    let mut names = Vec::new();
    for piece in svg.split("<text ").skip(1) {
        let (element, rest) = piece.split_once('>').unwrap();
        let (Some(y), Some(size)) = (attribute(element, "y"), attribute(element, "font-size"))
        else {
            continue;
        };
        let text = visible(&rest[..rest.find("</text>").unwrap()]);
        // Line-end names start at their anchor; legend entries do not name an anchor.
        if !text.starts_with('x') || !element.contains("text-anchor=\"start\"") {
            continue;
        }
        assert!(
            y - size >= 0.0 && y + 0.25 * size <= height,
            "a variable name at y = {y} leaves the {height}-pixel image"
        );
        names.push(text);
    }
    assert_eq!(names.len(), 2, "line-end names {names:?}");
}

/// The growth view draws only the target that the run used.
#[test]
fn growth_view_draws_only_the_run_target() {
    let growth = |history: &SsoRunHistory, target: Option<f64>| {
        sso_metric_views(
            history,
            &SsoMetricOptions {
                target_accepted_fraction: target,
                ..SsoMetricOptions::default()
            },
        )
        .map(|views| {
            views
                .into_iter()
                .find(|v| v.name == "GrowthRate")
                .unwrap()
                .plot
                .svg
        })
    };
    let history = box_fixture();
    assert!(
        growth(&history, None)
            .unwrap()
            .contains("target purity 0.7")
    );
    let differs = growth(&history, Some(0.5)).unwrap_err().to_string();
    assert!(
        differs.contains("differs from the target of the run"),
        "{differs}"
    );
    let not_adapted = SsoRunHistory {
        growth_target: GrowthTarget::NotAdapted,
        ..box_fixture()
    };
    let unused = growth(&not_adapted, Some(0.7)).unwrap_err().to_string();
    assert!(
        unused.contains("does not adapt its growth rate"),
        "{unused}"
    );
    assert!(
        !growth(&not_adapted, None)
            .unwrap()
            .contains("target purity")
    );
    let unrecorded = SsoRunHistory {
        growth_target: GrowthTarget::Unrecorded,
        ..box_fixture()
    };
    assert!(
        growth(&unrecorded, Some(0.7))
            .unwrap()
            .contains("target purity 0.7")
    );
}

/// An early peak far above the trimmed measure is marked on the top edge and named in the caption.
#[test]
fn off_scale_measure_names_its_value() {
    // The peak 100 lies above five times the largest trimmed measure 1.8, so the axis stops at 4.5.
    let views = sso_metric_views(&box_fixture(), &SsoMetricOptions::default()).unwrap();
    let total = &views[0];
    assert_eq!(total.name, "TotalMeasure");
    assert!(
        visible(&total.plot.svg)
            .contains("off scale, marked at the top: V before trimming at k = 1: 100"),
        "{}",
        visible(&total.plot.svg)
    );
}

/// Unequal measures with equal rounding keep their digits; a missing one is not stated.
#[test]
fn returned_measure_equal_to_three_digits_is_not_called_equal() {
    // The last measure after trimming is 1.5; 1.5004 rounds to 1.50 at three digits.
    let history = SsoRunHistory {
        final_measure: Some(1.5004),
        ..box_fixture()
    };
    let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
    let text = visible(&views[0].plot.svg);
    assert!(text.contains("last iteration V = 1.5 "), "{text}");
    assert!(text.contains("returned V = 1.5004"), "{text}");
    assert!(!text.contains("= last iteration"), "{text}");
    // A run without a returned measure states only the last one.
    let history = SsoRunHistory {
        final_measure: None,
        ..box_fixture()
    };
    let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
    let text = visible(&views[0].plot.svg);
    assert!(text.contains("returned V: not recorded"), "{text}");
    assert!(!text.contains("returned V ="), "{text}");
}

/// Measures more than eight decades below the peak are marked on the bottom edge and named.
#[test]
fn tiny_early_measures_are_marked_below_the_log_axis() {
    // The axis spans 10^-8 to 10^0 below the peak 0.5; the first two measures lie below it.
    let measures = vec![1e-20, 1e-12, 1e-3, 0.5, 0.1];
    let history = SsoRunHistory {
        measure_before_trim: measures.clone(),
        measure_after_trim: measures,
        normalized_measure: None,
        final_measure: Some(0.1),
        ..shared(SsoRunKind::Box)
    };
    let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
    let text = visible(&views[0].plot.svg);
    assert!(
        text.contains("off scale, marked at the bottom: V after trimming at k = 1: 1.00 × 10-20; k = 2: 1.00 × 10-12"),
        "{text}"
    );
}

/// Misaligned series and a stage of the wrong run kind are input errors.
#[test]
fn misaligned_series_are_input_errors() {
    let short = SsoRunHistory {
        purity: vec![0.5, 0.6, 0.75, 0.9],
        ..box_fixture()
    };
    let error = sso_metric_views(&short, &SsoMetricOptions::default()).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message == "every per-iteration series must have one value per iteration"),
        "{error}"
    );
    let mut shaped = box_fixture();
    shaped.stage_times.push(StageTimeSeries {
        stage: SsoStage::Shape,
        seconds: vec![0.0; 5],
    });
    let error = sso_metric_views(&shaped, &SsoMetricOptions::default()).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message == "stage shape applies only to component histories"),
        "{error}"
    );
}

/// Read one reference-vector file of this crate.
fn reference(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return the visible text of SVG markup: the tags removed, entities decoded, and the minus sign
/// written as a hyphen. Each `<text>` element starts a new word, so a wrapped note reads as one
/// line.
fn visible(svg: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for (i, c) in svg.char_indices() {
        match c {
            '<' => {
                inside = true;
                if svg[i..].starts_with("<text") && !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            '>' => inside = false,
            // A zero-width space carries a spacing shift; it is not visible text.
            '\u{200B}' => {}
            _ if !inside => out.push(c),
            _ => {}
        }
    }
    out.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace('\u{2212}', "-")
}

/// The view names and texts of the three fixtures match DesignOptPy.
#[test]
fn metric_views_match_the_reference_vectors() {
    let vectors = reference("G015-metric-views.json");
    for case in vectors["cases"].as_array().unwrap() {
        let history = match case["name"].as_str().unwrap() {
            "box" => box_fixture(),
            "component" => component_fixture(),
            "sparse" => sparse_fixture(),
            other => panic!("unknown case {other}"),
        };
        let views = sso_metric_views(&history, &SsoMetricOptions::default()).unwrap();
        let names: Vec<&str> = views.iter().map(|v| v.name.as_str()).collect();
        let expected: Vec<&str> = case["views"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(names, expected, "case {}", case["name"]);
        for (view, texts) in case["texts"].as_object().unwrap() {
            let svg = visible(&views.iter().find(|v| v.name == *view).unwrap().plot.svg);
            for text in texts.as_array().unwrap() {
                // The SVG writes a subscript as a smaller text, without the underscore.
                let text = text.as_str().unwrap().replace('_', "");
                assert!(
                    svg.contains(&text),
                    "case {}: {view} lacks {text}",
                    case["name"]
                );
            }
        }
    }
}
