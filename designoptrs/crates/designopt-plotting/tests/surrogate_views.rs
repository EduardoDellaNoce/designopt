//! Model section, classifier training, and cross-validation figures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{BAD_COLOR, FigureColumn, FigureShape, GOOD_COLOR};
use designopt_plotting::{
    AxesOptions, CandidateSliceData, ClassLabels, FigureOptions, classifier_training_scene,
    classifier_training_svg,
};
use designopt_plotting::{
    CrossValidationData, CrossValidationPanels, CrossValidationPlotOptions, RegressionMetricsView,
    cross_validation_svg,
};
use designopt_plotting::{
    DesignOptError, Result, SectionPlotOptions, SectionPrediction, surrogate_sections_svg,
};
use ndarray::Array1;
use ndarray::{Array2, ArrayView2, array};
use serde_json::Value;
use std::path::Path;

#[path = "support/svg_elements.rs"]
mod svg_elements;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Convert a JSON list of number lists into a matrix.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .expect("list of rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|item| item.as_f64().expect("number"))
                .collect()
        })
        .collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.concat()).expect("rectangular matrix")
}

/// Convert a JSON list of rows into a matrix with `columns` columns; `[]` gives zero rows.
fn matrix_with_columns(value: &Value, columns: usize) -> Array2<f64> {
    let rows = matrix(value);
    if rows.nrows() == 0 {
        Array2::zeros((0, columns))
    } else {
        assert_eq!(rows.ncols(), columns, "column count");
        rows
    }
}

/// Parse an SVG document completely and fail on malformed XML.
fn parse(svg: &str) {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
}

/// Return an affine prediction `x1 + 2 x2 + 0.5` in each measure column, with a constant deviation.
fn affine(query: ArrayView2<'_, f64>, measures: usize) -> SectionPrediction {
    let mean = Array2::from_shape_fn((query.nrows(), measures), |(row, _)| {
        query
            .row(row)
            .iter()
            .enumerate()
            .map(|(j, x)| (j + 1) as f64 * x)
            .sum::<f64>()
            + 0.5
    });
    SectionPrediction {
        standard_deviation: Some(Array2::from_elem(mean.dim(), 0.1)),
        mean,
        includes_observation_noise: Some(true),
    }
}

/// The section queries equal the queries that DesignOptPy sends to a recording model.
#[test]
fn section_queries_match_the_reference_vector() -> Result<()> {
    let vector = reference_vector("G149-section-queries.json");
    // The training mean differs from the midpoint of the range, so a wrong center shows.
    let designs = matrix(&vector["training_designs"]);
    let measures = matrix(&vector["training_measures"]);
    let points = vector["interpolation_points"].as_u64().expect("count") as usize;
    let cases = vector["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let variable_indices = case["variable_indices"].as_array().map(|items| {
            items
                .iter()
                .map(|item| item.as_u64().expect("index") as usize)
                .collect()
        });
        let mut queries: Vec<Array2<f64>> = Vec::new();
        let mut predict = |query: ArrayView2<'_, f64>| {
            queries.push(query.to_owned());
            Ok(affine(query, measures.ncols()))
        };
        let options = SectionPlotOptions {
            interpolation_points: points,
            variable_indices,
            ..Default::default()
        };
        surrogate_sections_svg(designs.view(), measures.view(), &mut predict, &options)?;
        let expected = case["queries"].as_array().expect("queries");
        assert_eq!(queries.len(), expected.len(), "{name}: call count");
        for (query, wanted) in queries.iter().zip(expected) {
            let wanted = matrix(&wanted["query"]);
            assert_eq!(query.dim(), wanted.dim(), "{name}: query shape");
            for (value, target) in query.iter().zip(&wanted) {
                assert!(
                    (value - target).abs() <= 1e-12,
                    "{name}: {query} != {wanted}"
                );
            }
        }
    }
    Ok(())
}

/// Invalid section options are input errors before the first prediction call.
#[test]
fn section_options_are_validated_before_prediction() {
    let designs = array![[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 2.5]];
    let measures = array![[1.0], [2.0], [3.0], [4.0]];
    let cases = [
        (
            SectionPlotOptions {
                interpolation_points: 1,
                ..Default::default()
            },
            "interpolation_points must be an integer of at least two",
        ),
        (
            SectionPlotOptions {
                variable_indices: Some(Vec::new()),
                ..Default::default()
            },
            "variable_indices must select at least one column",
        ),
        (
            SectionPlotOptions {
                variable_indices: Some(vec![2]),
                ..Default::default()
            },
            "variable_indices must lie below the column count 2",
        ),
        (
            SectionPlotOptions {
                measure_indices: Some(vec![1]),
                ..Default::default()
            },
            "measure_indices must lie below the column count 1",
        ),
        (
            SectionPlotOptions {
                design_variable_names: Some(vec!["width".into()]),
                ..Default::default()
            },
            "design variable names must match the number of columns",
        ),
        (
            SectionPlotOptions {
                measure_names: Some(vec!["mass".into(), "cost".into()]),
                ..Default::default()
            },
            "measure names must match the number of columns",
        ),
    ];
    for (options, text) in cases {
        let mut calls = 0;
        let mut predict = |query: ArrayView2<'_, f64>| {
            calls += 1;
            Ok(affine(query, 1))
        };
        let result =
            surrogate_sections_svg(designs.view(), measures.view(), &mut predict, &options);
        assert!(
            matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == text),
            "{text}: {result:?}"
        );
        assert_eq!(calls, 0, "{text}: the model was called");
    }
}

/// A section draws the uncertainty band only for a prediction with deviations.
#[test]
fn section_band_appears_only_with_deviations() -> Result<()> {
    let designs = array![[0.0], [1.0], [2.0], [3.0]];
    let measures = array![[0.4], [1.6], [2.4], [3.6]];
    for with_deviations in [true, false] {
        let mut predict = |query: ArrayView2<'_, f64>| {
            let mut prediction = affine(query, 1);
            if !with_deviations {
                prediction.standard_deviation = None;
            }
            Ok(prediction)
        };
        let plot = surrogate_sections_svg(
            designs.view(),
            measures.view(),
            &mut predict,
            &SectionPlotOptions::default(),
        )?;
        parse(&plot.svg);
        assert_eq!((plot.plotted, plot.skipped), (4, 0));
        // The training data are finite, so the figure has no count note.
        assert!(!plot.svg.contains("omitted as nonfinite"));
        assert_eq!(plot.svg.contains("±2 standard deviations"), with_deviations);
        assert_eq!(
            plot.svg.contains("includes observation noise"),
            with_deviations
        );
    }
    Ok(())
}

/// The narrow-band note follows the band width when the vertical axis span overflows.
#[test]
fn narrow_band_note_holds_when_the_axis_span_overflows() -> Result<()> {
    let designs = array![[0.0], [1.0]];
    let measures = array![[-1e308], [1e308]];
    // The span is near 2e308: 1e307 gives a band of about 19 %, and 1e305 about 0.2 %.
    for (deviation, narrow) in [(1e307, false), (1e305, true)] {
        let mut predict = |query: ArrayView2<'_, f64>| {
            Ok(SectionPrediction {
                mean: Array2::zeros((query.nrows(), 1)),
                standard_deviation: Some(Array2::from_elem((query.nrows(), 1), deviation)),
                includes_observation_noise: Some(true),
            })
        };
        let plot = surrogate_sections_svg(
            designs.view(),
            measures.view(),
            &mut predict,
            &SectionPlotOptions::default(),
        )?;
        parse(&plot.svg);
        assert_eq!(
            plot.svg.contains("band narrower than 2 %"),
            narrow,
            "deviation {deviation:e}"
        );
    }
    Ok(())
}

/// A prediction with a wrong column count or a nonfinite mean is an evaluation error.
#[test]
fn malformed_section_predictions_are_evaluation_errors() {
    let designs = array![[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 2.5]];
    let measures = array![[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0]];
    for width in [1, 3] {
        let mut predict = |query: ArrayView2<'_, f64>| Ok(affine(query, width));
        let result = surrogate_sections_svg(
            designs.view(),
            measures.view(),
            &mut predict,
            &SectionPlotOptions::default(),
        );
        assert!(
            matches!(&result, Err(DesignOptError::Evaluation(message)) if message == "section predictions must be finite, with one row per query design and one column per measure"),
            "{result:?}"
        );
    }
    let mut predict = |query: ArrayView2<'_, f64>| {
        let mut prediction = affine(query, 2);
        prediction.mean[[0, 1]] = f64::NAN;
        Ok(prediction)
    };
    let result = surrogate_sections_svg(
        designs.view(),
        measures.view(),
        &mut predict,
        &SectionPlotOptions::default(),
    );
    assert!(matches!(result, Err(DesignOptError::Evaluation(_))));
}

/// The positive-class partition and legend texts match DesignOptPy for every reference case.
#[test]
fn positive_class_partition_matches_the_reference_vector() -> Result<()> {
    let vector = reference_vector("G152-positive-class.json");
    let cases = vector["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 7);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let planar = matrix_with_columns(&case["samples"], 2);
        let samples = Array2::from_shape_fn((planar.nrows(), 3), |(row, column)| {
            if column < 2 {
                planar[[row, column]]
            } else {
                0.0
            }
        });
        let items = case["labels"].as_array().expect("labels");
        let booleans: Vec<bool> = items.iter().filter_map(Value::as_bool).collect();
        let numbers: Vec<f64> = items.iter().filter_map(Value::as_f64).collect();
        let texts: Vec<&str> = items.iter().filter_map(Value::as_str).collect();
        let positive = &case["positive_class"];
        let labels = match case["label_kind"].as_str().expect("kind") {
            "boolean" => ClassLabels::Boolean {
                labels: &booleans,
                positive_class: positive.as_bool(),
            },
            "numeric" => ClassLabels::Numeric {
                labels: &numbers,
                positive_class: positive.as_f64(),
            },
            "text" => ClassLabels::Text {
                labels: &texts,
                positive_class: positive.as_str(),
            },
            kind => panic!("unknown label kind {kind}"),
        };
        let scene = classifier_training_scene(samples.view(), labels, None)?;
        let drawn = |color: [u8; 3]| -> Vec<[f64; 3]> {
            scene
                .points
                .iter()
                .filter(|point| point.color == color)
                .map(|point| point.position)
                .collect()
        };
        let expected = |key: &str| -> Vec<[f64; 3]> {
            matrix_with_columns(&case[key], 2)
                .rows()
                .into_iter()
                .map(|row| [row[0], row[1], 0.0])
                .collect()
        };
        assert_eq!(
            drawn(GOOD_COLOR),
            expected("accepted_rows"),
            "{name}: accepted rows"
        );
        assert_eq!(
            drawn(BAD_COLOR),
            expected("rejected_rows"),
            "{name}: rejected rows"
        );
        let legend: Vec<&str> = scene
            .legend
            .iter()
            .map(|entry| entry.label.as_str())
            .collect();
        let wanted = [
            case["accepted_label"].as_str().expect("text"),
            case["rejected_label"].as_str().expect("text"),
        ];
        assert_eq!(legend, wanted, "{name}: legend");
    }
    Ok(())
}

/// The training figure names groups and support vectors and counts only training rows.
#[test]
fn training_svg_names_groups_and_support_vectors() -> Result<()> {
    let samples = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let support = array![[1.0, 0.0]];
    let labels = ClassLabels::Boolean {
        labels: &[false, true, true],
        positive_class: None,
    };
    let options = FigureOptions::default();
    let plot = classifier_training_svg(
        samples.view(),
        labels,
        Some(support.view()),
        None,
        &options,
        &AxesOptions::default(),
    )?;
    parse(&plot.svg);
    assert_eq!((plot.plotted, plot.skipped), (3, 0));
    for text in [
        "accepted (label: true) (2)",
        "rejected (label: false) (1)",
        "support vector (1)",
    ] {
        assert!(plot.svg.contains(text), "{text}");
    }
    // Nothing is omitted, so the figure has no count note.
    assert!(!plot.svg.contains("omitted as nonfinite"));
    let plain = classifier_training_svg(
        samples.view(),
        labels,
        None,
        None,
        &options,
        &AxesOptions::default(),
    )?;
    assert!(!plain.svg.contains("support vector"));
    Ok(())
}

/// A decision region draws the predicted sides under the markers and names them in the legend.
#[test]
fn training_svg_draws_a_decision_region_under_the_markers() -> Result<()> {
    let samples = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let labels = ClassLabels::Boolean {
        labels: &[false, true, true],
        positive_class: None,
    };
    let region = CandidateSliceData {
        dimensions: vec![0, 1],
        envelope: vec![[0.0, 1.0], [0.0, 1.0]],
        filled_triangles: vec![[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0]]],
        ..CandidateSliceData::default()
    };
    let plot = classifier_training_svg(
        samples.view(),
        labels,
        None,
        Some(&region),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )?;
    parse(&plot.svg);
    for text in [
        "decision boundary",
        "predicted accepted",
        "predicted rejected",
        "outside the prediction range (training extrema)",
    ] {
        assert!(plot.svg.contains(text), "{text}");
    }
    assert!(plot.svg.contains("url(#classifier-rejected)"));
    let flat = CandidateSliceData {
        envelope: vec![[0.0, 1.0]],
        ..region
    };
    let error = classifier_training_svg(
        samples.view(),
        labels,
        None,
        Some(&flat),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("two-dimensional slice"));
    Ok(())
}

/// Invalid labels and positive classes are input errors with the shared texts.
#[test]
fn positive_class_errors_use_the_shared_texts() {
    let samples = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let cases = [
        (
            ClassLabels::Text {
                labels: &["bad", "good"],
                positive_class: Some("fair"),
            },
            "positive_class must equal one of the training labels",
        ),
        (
            ClassLabels::Numeric {
                labels: &[1.0, f64::NAN],
                positive_class: None,
            },
            "labels must not contain NaN",
        ),
        (
            ClassLabels::Boolean {
                labels: &[true],
                positive_class: None,
            },
            "labels must contain one entry per training sample",
        ),
    ];
    for (labels, text) in cases {
        let result = classifier_training_scene(samples.view(), labels, None);
        assert!(
            matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == text),
            "{text}: {result:?}"
        );
    }
}

/// Decode one number of a reference vector, including the tag `{"state": "nonfinite", "value": "nan"}`.
fn tagged_number(value: &Value) -> f64 {
    match value.as_f64() {
        Some(number) => number,
        None => match value["value"].as_str() {
            Some("nan") => f64::NAN,
            Some("positive_infinity") => f64::INFINITY,
            Some("negative_infinity") => f64::NEG_INFINITY,
            _ => panic!("unknown number {value}"),
        },
    }
}

/// Decode one list of tagged numbers of a reference vector.
fn tagged_vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(tagged_number)
        .collect()
}

/// Return the view of an owned pair of metric vectors: the coefficients of determination and the errors.
fn metric_view((r_squared, rmse): &(Array1<f64>, Array1<f64>)) -> RegressionMetricsView<'_> {
    RegressionMetricsView {
        r_squared: r_squared.view(),
        rmse: rmse.view(),
    }
}

/// Return the nested panel documents of a composed figure, in drawing order.
fn panels(svg: &str) -> Vec<&str> {
    svg.split("<svg x=\"")
        .skip(1)
        .map(|panel| &panel[..panel.find("</svg>").expect("closed panel")])
        .collect()
}

/// Return the text of `svg` without its tags, so "R" and its superscript "2" read "R2".
fn plain(svg: &str) -> String {
    let mut text = String::with_capacity(svg.len());
    let mut in_tag = false;
    for c in svg.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => text.push(c),
            _ => {}
        }
    }
    text
}

/// Write a value with three significant digits and a U+2212 minus, as the panel titles do.
fn three_digits(value: f64) -> String {
    let decimals = (2 - value.abs().log10().floor() as i32).max(0) as usize;
    let text = format!("{value:.decimals$}");
    let text = if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        &text
    };
    text.replace('-', "\u{2212}")
}

/// A low pooled panel whose metrics title breaks keeps its data area and grows by the title line.
#[test]
fn low_panel_with_a_broken_title_renders() -> Result<()> {
    let truth = array![[0.0], [1.0], [2.0]];
    let predictions = array![[0.1], [1.1], [2.1]];
    let pooled = (array![0.985], array![0.1]);
    let data = CrossValidationData {
        true_measures: truth.view(),
        predictions: predictions.view(),
        fold_index: &[0, 1, 2],
        metrics: metric_view(&pooled),
        fold_metrics: &[],
    };
    let options = CrossValidationPlotOptions {
        panel_height: 200,
        ..Default::default()
    };
    let plot = cross_validation_svg(&data, &options)?;
    assert!(plain(&plot.svg).contains("RMSE = 0.100"));
    Ok(())
}

/// A grid higher than √2 reaches φ with taller data areas, or keeps its natural height when its
/// range cannot be widened exactly; no finite marker is clipped and no gap appears between rows.
#[test]
fn tall_grid_grows_its_panels_to_the_golden_portrait() -> Result<()> {
    // Six held-out rows of identical values per measure, in rows of five folds, 320 x 280 pixel
    // panels. Three measures of six folds give six grid rows, 1285 x 1872 pixels at the natural
    // panel height, where each data area is a square of 176 pixels. Seven or eight measures of
    // five folds give one grid row per measure. Widened subnormal ends round away from the data,
    // and widened ends at `-f64::MAX` overflow.
    let attribute = |tag: &str, name: &str| -> f64 {
        let value = tag.split(&format!(" {name}=\"")).nth(1).expect("attribute");
        value[..value.find('"').expect("closed")]
            .parse()
            .expect("number")
    };
    let u = f64::from_bits(1);
    let ordinary = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let large = ordinary.map(|value| value * 1e306);
    let subnormal = [3.0 * u, 3.0 * u, 3.0 * u, 3.0 * u, 3.0 * u, 7.0 * u];
    let six_folds = [0, 1, 2, 3, 4, 5];
    let five_folds = [0, 1, 2, 3, 4, 0];
    // (name, values, measures, folds, golden height expected)
    let cases = [
        ("ordinary", ordinary, 3, &six_folds, true),
        ("large", large, 3, &six_folds, true),
        ("subnormal", subnormal, 8, &five_folds, false),
        ("-f64::MAX", [-f64::MAX; 6], 7, &five_folds, false),
    ];
    for (name, values, measures, fold_index, golden_expected) in cases {
        let truth = Array2::from_shape_fn((6, measures), |(row, _)| values[row]);
        let fit = (
            Array1::from_elem(measures, 0.99),
            Array1::from_elem(measures, 0.1),
        );
        let folds = vec![Some(metric_view(&fit)); fold_index.iter().max().unwrap() + 1];
        let data = CrossValidationData {
            true_measures: truth.view(),
            predictions: truth.view(),
            fold_index,
            metrics: metric_view(&fit),
            fold_metrics: &folds,
        };
        let options = CrossValidationPlotOptions {
            panels: CrossValidationPanels::PerFold,
            max_columns: 5,
            panel_width: 320,
            panel_height: 280,
            ..Default::default()
        };
        let plot = cross_validation_svg(&data, &options)?;
        // The first panel of each grid row starts where the row above it ends.
        let panels = panels(&plot.svg);
        let rows: Vec<(f64, f64)> = panels
            .iter()
            .filter(|panel| panel.starts_with("0\""))
            .map(|panel| (attribute(panel, "y"), attribute(panel, "height")))
            .collect();
        for pair in rows.windows(2) {
            assert!(
                (pair[1].0 - (pair[0].0 + pair[0].1)).abs() < 1e-9,
                "{name}: {rows:?}"
            );
        }
        // Every marker center lies in the data area of its panel, within the written rounding.
        let mut markers = 0;
        for panel in &panels {
            let clip = panel.split("-data\"><rect").nth(1).expect("data area");
            let (x, y) = (attribute(clip, "x"), attribute(clip, "y"));
            let (right, bottom) = (x + attribute(clip, "width"), y + attribute(clip, "height"));
            for circle in panel.split("<circle").skip(1) {
                let (cx, cy) = (attribute(circle, "cx"), attribute(circle, "cy"));
                assert!(
                    (x - 0.01..=right + 0.01).contains(&cx)
                        && (y - 0.01..=bottom + 0.01).contains(&cy),
                    "{name}: marker ({cx}, {cy}) outside ({x}, {y})..({right}, {bottom})"
                );
                markers += 1;
            }
        }
        assert_eq!(markers, 6 * measures, "{name}");
        let [width, height] = plot.size()?;
        let golden = (f64::from(width) * std::f64::consts::GOLDEN_RATIO).round() as u32;
        if golden_expected {
            assert_eq!(height, golden, "{name}");
            // The first data area takes the added height: 176 pixels wide and higher than wide.
            let clip = panels[0].split("-data\"><rect").nth(1).expect("data area");
            let area = (attribute(clip, "width"), attribute(clip, "height"));
            assert_eq!(area.0, 176.0, "{name}");
            assert!(area.1 > 200.0, "{name}: data area {area:?}");
        } else {
            assert!(height < golden, "{name}: {width} x {height}");
        }
    }
    Ok(())
}

/// The per-fold figure draws one panel per fold with its rows and metrics, and a pooled footer.
#[test]
fn per_fold_panels_match_the_reference_vector() -> Result<()> {
    let vector = reference_vector("G150-fold-panels.json");
    let truth = matrix(&vector["true_measures"]);
    let predictions = matrix(&vector["predictions"]);
    let fold_index: Vec<usize> = vector["fold_index"]
        .as_array()
        .expect("folds")
        .iter()
        .map(|fold| fold.as_u64().expect("fold") as usize)
        .collect();
    let metric = |value: &Value| {
        (
            tagged_vector(&value["r_squared"]),
            tagged_vector(&value["rmse"]),
        )
    };
    let pooled = metric(&vector["metrics"]);
    let folds: Vec<(Array1<f64>, Array1<f64>)> = vector["fold_metrics"]
        .as_array()
        .expect("fold metrics")
        .iter()
        .map(metric)
        .collect();
    let fold_views: Vec<Option<RegressionMetricsView<'_>>> =
        folds.iter().map(metric_view).map(Some).collect();
    let data = CrossValidationData {
        true_measures: truth.view(),
        predictions: predictions.view(),
        fold_index: &fold_index,
        metrics: metric_view(&pooled),
        fold_metrics: &fold_views,
    };
    let options = CrossValidationPlotOptions {
        panels: CrossValidationPanels::PerFold,
        ..Default::default()
    };
    let plot = cross_validation_svg(&data, &options)?;
    parse(&plot.svg);
    let expected = vector["panels"].as_array().expect("panels");
    let points: usize = expected
        .iter()
        .map(|panel| panel["points"].as_u64().expect("points") as usize)
        .sum();
    assert_eq!((plot.plotted, plot.skipped), (points, 0));
    let drawn = panels(&plot.svg);
    assert_eq!(drawn.len(), expected.len());
    for (panel, wanted) in drawn.iter().zip(expected) {
        let fold = wanted["fold"].as_u64().expect("fold") as usize;
        let r_squared = tagged_number(&wanted["r_squared"]);
        let r_text = if r_squared.is_finite() {
            three_digits(r_squared)
        } else {
            "unavailable".into()
        };
        let title = format!(
            "fold {}: R2 = {r_text}, RMSE = {}",
            fold + 1,
            three_digits(tagged_number(&wanted["rmse"]))
        );
        assert!(plain(panel).contains(&title), "missing title {title}");
        let markers = panel.matches("<circle").count();
        assert_eq!(
            markers,
            wanted["points"].as_u64().expect("points") as usize,
            "fold {fold}"
        );
    }
    // The pooled footer draws the default measure name as mathematics, not as raw markup.
    assert!(
        plot.svg
            .contains("all folds pooled: <tspan font-style=\"italic\">f</tspan>")
    );
    assert!(!plot.svg.contains("$f_{1}$"));
    // A fold without a metric record reads unavailable for both metrics.
    let missing = [fold_views[0], None, fold_views[2]];
    let plot = cross_validation_svg(
        &CrossValidationData {
            fold_metrics: &missing,
            ..data
        },
        &options,
    )?;
    // The title is wider than its panel, so it breaks after R2.
    assert!(plain(&plot.svg).contains("fold 2: R2 = unavailable"));
    assert!(plot.svg.contains(">RMSE = unavailable<"));
    Ok(())
}

/// A wrapped footer keeps a separator inside a subscript or an entity in one well-formed line.
#[test]
fn pooled_footer_wraps_markup_with_inner_separators() -> Result<()> {
    let truth = array![[0.0], [1.0], [2.0]];
    let predictions = array![[0.1], [0.9], [2.2]];
    let fold_index = [0, 0, 0];
    let (r_squared, rmse) = (array![f64::NAN], array![0.1]);
    let metrics = RegressionMetricsView {
        r_squared: r_squared.view(),
        rmse: rmse.view(),
    };
    let data = CrossValidationData {
        true_measures: truth.view(),
        predictions: predictions.view(),
        fold_index: &fold_index,
        metrics,
        fold_metrics: &[Some(metrics)],
    };
    for name in [
        r"$\mathrm{RMSE}_{lift, drag}$",
        "$f_{lift coefficient & drag coefficient}$",
    ] {
        let options = CrossValidationPlotOptions {
            panels: CrossValidationPanels::PerFold,
            measure_names: Some(vec![name.into()]),
            panel_width: 240,
            ..Default::default()
        };
        parse(&cross_validation_svg(&data, &options)?.svg);
    }
    Ok(())
}

/// A metric in power form reads as a power in the panel titles and the footer, not as escaped
/// markup.
#[test]
fn power_form_metrics_read_as_powers_in_the_captions() -> Result<()> {
    let truth = array![[0.0], [1.0], [2.0]];
    let predictions = array![[0.0], [1.0], [2.00003]];
    let fold_index = [0, 0, 0];
    let (r_squared, rmse) = (array![0.5], array![1.5e-5]);
    let metrics = RegressionMetricsView {
        r_squared: r_squared.view(),
        rmse: rmse.view(),
    };
    let data = CrossValidationData {
        true_measures: truth.view(),
        predictions: predictions.view(),
        fold_index: &fold_index,
        metrics,
        fold_metrics: &[Some(metrics)],
    };
    for panels in [
        CrossValidationPanels::Pooled,
        CrossValidationPanels::PerFold,
    ] {
        let options = CrossValidationPlotOptions {
            panels,
            ..Default::default()
        };
        let plot = cross_validation_svg(&data, &options)?;
        parse(&plot.svg);
        assert!(
            !plot.svg.contains("&lt;tspan"),
            "escaped markup: {panels:?}"
        );
        assert!(plain(&plot.svg).contains("RMSE = 1.50×10−5"), "{panels:?}");
    }
    Ok(())
}

/// Metric titles need one metric record per fold.
#[test]
fn fold_metric_count_must_match_folds() -> Result<()> {
    let truth = array![[0.0], [1.0], [2.0]];
    let predictions = array![[0.1], [0.9], [2.2]];
    let fold_index = [0, 1, 2];
    let (r_squared, rmse) = (array![0.9], array![0.1]);
    let metrics = RegressionMetricsView {
        r_squared: r_squared.view(),
        rmse: rmse.view(),
    };
    let data = CrossValidationData {
        true_measures: truth.view(),
        predictions: predictions.view(),
        fold_index: &fold_index,
        metrics,
        fold_metrics: &[Some(metrics), Some(metrics)],
    };
    let options = CrossValidationPlotOptions {
        panels: CrossValidationPanels::PerFold,
        ..Default::default()
    };
    let result = cross_validation_svg(&data, &options);
    assert!(
        matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == "fold_metrics must hold one record per fold"),
        "{result:?}"
    );
    let plot = cross_validation_svg(
        &data,
        &CrossValidationPlotOptions {
            show_metrics: false,
            ..options
        },
    )?;
    assert_eq!(panels(&plot.svg).len(), 3);
    assert!(plot.svg.contains("fold 3"));
    Ok(())
}

/// The pooled layout draws one panel per measure and omits and counts an overflowing residual.
#[test]
fn pooled_layout_draws_one_panel_per_measure() -> Result<()> {
    let truth = array![[0.0, 1.0], [1.0, 2.0], [2.0, 1e308]];
    let predictions = array![[0.1, 1.1], [0.9, 2.1], [2.2, -1e308]];
    let fold_index = [0, 1, 0];
    let (r_squared, rmse) = (array![0.75, 0.25], array![0.5, 2.0]);
    let (fold_r_squared, fold_rmse) = (array![0.125, 0.125], array![0.125, 0.125]);
    let fold = RegressionMetricsView {
        r_squared: fold_r_squared.view(),
        rmse: fold_rmse.view(),
    };
    let data = CrossValidationData {
        true_measures: truth.view(),
        predictions: predictions.view(),
        fold_index: &fold_index,
        metrics: RegressionMetricsView {
            r_squared: r_squared.view(),
            rmse: rmse.view(),
        },
        fold_metrics: &[Some(fold), Some(fold)],
    };
    let plot = cross_validation_svg(&data, &CrossValidationPlotOptions::default())?;
    parse(&plot.svg);
    assert_eq!((plot.plotted, plot.skipped), (2 * 3, 0));
    let drawn = panels(&plot.svg);
    assert_eq!(drawn.len(), 2);
    // Three significant digits with trailing zeros, as in the Python view.
    assert!(plain(drawn[0]).contains("R2 = 0.750, RMSE = 0.500"));
    assert!(plain(drawn[1]).contains("R2 = 0.250, RMSE = 2.00"));
    assert!(!plot.svg.contains("0.125"));
    assert!(
        plot.svg
            .contains("held-out prediction (3 samples, 2 folds)")
    );
    let plot = cross_validation_svg(
        &data,
        &CrossValidationPlotOptions {
            show_residuals: true,
            ..Default::default()
        },
    )?;
    parse(&plot.svg);
    assert_eq!((plot.plotted, plot.skipped), (2 * 3 * 2 - 1, 1));
    assert!(
        plot.svg
            .contains("error = held-out prediction − observation")
    );
    assert!(
        plot.svg
            .contains("held-out predictions shown: 11; omitted as nonfinite: 1")
    );
    Ok(())
}

/// `max_points` bounds the drawn markers, not the omitted ones.
#[test]
fn cross_validation_budget_counts_drawn_markers() -> Result<()> {
    let truth = array![[1e308], [0.0]];
    let predictions = array![[-1e308], [0.5]];
    let fold_index = [0, 1];
    let (r_squared, rmse) = (array![0.5], array![1.0]);
    let metrics = RegressionMetricsView {
        r_squared: r_squared.view(),
        rmse: rmse.view(),
    };
    let data = CrossValidationData {
        true_measures: truth.view(),
        predictions: predictions.view(),
        fold_index: &fold_index,
        metrics,
        fold_metrics: &[],
    };
    let options = |max_points: usize| CrossValidationPlotOptions {
        show_residuals: true,
        max_points,
        ..Default::default()
    };
    let plot = cross_validation_svg(&data, &options(3))?;
    // The first row draws its comparison marker but omits its residual, whose error overflows.
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    let result = cross_validation_svg(&data, &options(2));
    assert!(
        matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == "cross-validation markers over all panels exceed max_points"),
        "{result:?}"
    );
    Ok(())
}

/// The class keys of the training view copy the radius of the plotted class markers.
#[test]
fn training_keys_copy_the_class_marker_radius() -> Result<()> {
    let samples = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let labels = ClassLabels::Boolean {
        labels: &[false, true, true],
        positive_class: None,
    };
    let figure = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Single);
    let plot = classifier_training_svg(
        samples.view(),
        labels,
        None,
        None,
        &figure,
        &AxesOptions::default(),
    )?;
    // The accepted group is drawn as circles: two plotted markers and one legend key.
    let radii: Vec<f64> = svg_elements::elements(&plot.svg)
        .iter()
        .filter(|e| e.name == "circle")
        .map(|circle| circle.number("r"))
        .collect();
    assert_eq!(radii.len(), 3, "{radii:?}");
    assert!(
        radii.iter().all(|r| (r - radii[0]).abs() < 0.01),
        "{radii:?}"
    );
    Ok(())
}
