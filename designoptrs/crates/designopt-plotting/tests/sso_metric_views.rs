//! Behavior tests of the single-run SSO view suite: view order, skip rules, target rule, texts,
//! input errors, and agreement with the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::FigureColumn;
use designopt_plotting::{
    DesignOptError, GrowthTarget, SsoBoxBounds, SsoMetricOptions, SsoPhase, SsoRunHistory,
    SsoRunKind, SsoStage, StageTimeSeries, sso_metric_views,
};
use ndarray::{Array2, Axis, array};
use serde_json::Value;
use std::path::Path;

/// Stage times of the box fixture per iteration: the nine stages of the box metrics, summing to
/// 0.08 s, so 0.02 s of each 0.1 s iteration is not attributed to a stage.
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

/// Return the series shared by the box and the component fixture: five iterations, three of
/// exploration and two of consolidation, 20 samples each, an early measure peak of 100, and a
/// growth target of 0.7.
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

/// Return the box fixture: the shared series, two variables of normalized widths and bounds,
/// and the nine box stages.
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

/// Return the component fixture: the shared series, two components with raw and normalized
/// measures, the 13 component stages, and a padding share.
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
/// Fixture: [`box_fixture`].
///
/// Regression: a missing, extra, or reordered view.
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

/// The component fixture gives component measures and the padding view instead of the box views.
/// Fixture: [`component_fixture`].
///
/// Regression: box views on a component run, or a lost padding view.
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

/// Over more than 40 iterations, the padding share is drawn as a step area, and an iteration
/// without a recorded share (NaN) splits that area. Fixture: a component history of 41
/// exploration iterations with the share 0.5, NaN at iteration 21.
///
/// Regression: the dense fill joined the iterations on both sides of an unavailable share.
#[test]
fn dense_padding_area_leaves_an_unavailable_share_open() {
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

/// Without item matrices, bounds, stage times, and iteration time, only the views of the
/// recorded series remain; `cumulative_time` keeps the cumulative view. Fixture:
/// [`sparse_fixture`].
///
/// Regression: an empty view drawn for an unrecorded series.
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

/// A history without iterations gives no view.
///
/// Regression: a figure drawn from no evidence.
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

/// A view with one or two rows of panels is saved in the golden landscape frame: 640 x 396 pixels
/// at full width, with its title, legend, and notes inside. In a single column the frame is
/// 453 x 280; `TotalMeasure` fits it, and a view whose text would leave a row less than 60 pixels
/// grows instead. `IntervalBounds` with three variables keeps 84 pixels per variable row, and
/// `TotalTimeElapsed` keeps 30 pixels per stage bar, so both are higher than the frame. Fixture:
/// [`box_fixture`], and the same history with a third variable for the bounds.
///
/// Regression: a legend or note that grows a one- or two-row view beyond its golden frame, text
/// pushed out of a single-column view, or stacked rows squeezed into a frame too low for them.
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
        assert!(size[0] == 453 && size[1] >= 280, "{}: {size:?}", view.name);
        if view.name == "TotalMeasure" {
            assert_eq!(size, [453, 280]);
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

/// Return the value of the attribute `name` in one SVG element, such as `y` in `<text y="8.50">`,
/// or `None` when the element lacks it.
fn attribute(element: &str, name: &str) -> Option<f64> {
    let start = element.find(&format!(" {name}=\""))? + name.len() + 3;
    let end = start + element[start..].find('"')?;
    element[start..end].parse().ok()
}

/// Every line-end name of `IntervalSizeNormalized` stays inside the saved image when the name
/// stack is taller than the golden frame allows: the row grows to the stack height, and the
/// figure grows with it. The check reads every variable name with its own font size (the line-end
/// names and the legend entries); a name occupies one font size above its baseline and a quarter
/// font size below it. Fixture: the [`shared`] box series with 30 normalized interval columns,
/// all 0.9 before and after trimming, and default options.
///
/// Regression: the stack kept its spacing by pushing the lower names below the 396-pixel image.
#[test]
fn tall_name_stack_grows_the_item_view() {
    let widths = Array2::from_elem((5, 30), 0.9);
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
    assert!(height > 396.0, "the view keeps the 396-pixel frame");
    let mut names = 0;
    for piece in svg.split("<text ").skip(1) {
        let (element, rest) = piece.split_once('>').unwrap();
        let (Some(y), Some(size)) = (attribute(element, "y"), attribute(element, "font-size"))
        else {
            continue;
        };
        if !rest.starts_with('x') {
            continue;
        }
        names += 1;
        assert!(
            y - size >= 0.0 && y + 0.25 * size <= height,
            "a variable name at y = {y} leaves the {height}-pixel image"
        );
    }
    assert!(names >= 30, "only {names} variable names drawn");
}

/// The growth view draws the target that the run used, and only that one: the run's own target
/// without a caller value, an error for a different or an unused caller value, and the caller
/// value for precomputed metrics without a recorded target. Fixture: [`box_fixture`].
///
/// Regression: a target that the adaptation never used.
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

/// The early peak of 100 lies above five times the largest measure after trimming (1.8), so the
/// axis stops at 4.5 and the peak is named on the top edge. Fixture: [`box_fixture`].
///
/// Regression: an early peak that squeezes the run to the floor of the axes.
#[test]
fn off_scale_measure_names_its_value() {
    let views = sso_metric_views(&box_fixture(), &SsoMetricOptions::default()).unwrap();
    let total = &views[0];
    assert_eq!(total.name, "TotalMeasure");
    assert!(total.plot.svg.contains("k = 1: 100 (off scale)"));
}

/// Misaligned series and a stage of the wrong run kind are input errors with the documented
/// messages. Fixture: [`box_fixture`].
///
/// Regression: a silently truncated history, or a stage drawn on the wrong run kind.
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

/// Escape a reference text as the SVG writes it.
fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The view names and the view texts of the three fixtures equal those of DesignOptPy
/// (`G015-metric-views.json`): the final-value lines, the off-scale marks, the
/// `TotalTimeElapsed` row labels, bar texts, and title. Names and texts compare exactly after the
/// plain-text mapping of the specification; the derived series are compared by the private test
/// of `sso_metrics`.
///
/// Regression: view texts or skip decisions that differ from DesignOptPy.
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
            let svg = &views.iter().find(|v| v.name == *view).unwrap().plot.svg;
            for text in texts.as_array().unwrap() {
                let text = escaped(text.as_str().unwrap());
                assert!(
                    svg.contains(&text),
                    "case {}: {view} lacks {text}",
                    case["name"]
                );
            }
        }
    }
}
