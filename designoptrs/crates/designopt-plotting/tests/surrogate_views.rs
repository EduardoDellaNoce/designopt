//! Protect the section figure of a model: its queries, its validation, its band, and its prediction check.
//! Protect the classifier training figures: the positive-class groups, their legend texts, and the support
//! vectors. Protect the cross-validation figure: its fold partition, its metric titles, its counts, and its
//! marker budget.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{BAD_COLOR, GOOD_COLOR};
use designopt_plotting::{
    ClassLabels, PlotOptions, classifier_training_scene, classifier_training_svg,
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

/// Convert a JSON list of number lists into a matrix with `columns` columns. The files write a matrix
/// without rows as `[]`, which becomes a `(0, columns)` matrix.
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

/// The section queries equal the queries that DesignOptPy sends to a recording model: one call per selected
/// variable in column order, the training mean in every other column, and equally spaced values from the
/// training minimum to the training maximum in the varied column. The fixture has a mean that differs from the
/// midpoint of the range, and the cases select every variable and only the second one.
/// Tolerance: absolute `1e-12`; call counts compare exactly.
///
/// Regression: a wrong center, a wrong section range, a wrong point count, or a call for an unselected variable.
#[test]
fn section_queries_match_the_reference_vector() -> Result<()> {
    let vector = reference_vector("G149-section-queries.json");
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

/// Invalid options return `InvalidInput` with the shared texts before the first prediction call: one
/// interpolation point, an empty selection, an index equal to the column count, and a wrong name count.
/// The fixture has four training designs with two variables and one measure.
///
/// Regression: validation that runs after the first model call or that accepts these options.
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

/// With one design variable and one measure, a prediction with deviations draws the band: the legend names
/// `prediction ±2 standard deviations` and the note states that the band includes observation noise. The same
/// prediction without deviations draws neither. Both figures parse, count the four training points, and end
/// with the matching count note.
///
/// Regression: a band drawn without deviations, a missing band, or a wrong uncertainty-kind statement.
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
        assert!(
            plot.svg
                .contains("training points shown: 4; omitted as nonfinite: 0")
        );
        assert_eq!(plot.svg.contains("±2 standard deviations"), with_deviations);
        assert_eq!(
            plot.svg.contains("includes observation noise"),
            with_deviations
        );
    }
    Ok(())
}

/// The narrow-band note follows the band width also when the span of the vertical axis exceeds the largest
/// `f64`. The training measures `-1e308` and `1e308` give a span near `2e308`. A deviation of `1e307` gives a
/// band of about 19 % of that span, which is not narrow. A deviation of `1e305` gives about 0.2 %, which is.
///
/// Regression: an axis span that overflows to infinity and marks every band as narrower than 2 %.
#[test]
fn narrow_band_note_holds_when_the_axis_span_overflows() -> Result<()> {
    let designs = array![[0.0], [1.0]];
    let measures = array![[-1e308], [1e308]];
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

/// A prediction with a wrong column count or a nonfinite mean returns `Evaluation` with the shared text
/// instead of drawing a panel from the wrong columns.
///
/// Regression: a figure that reads past the predicted columns or draws a nonfinite section.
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

/// The accepted and the rejected groups of the classifier training scene and their legend texts equal those of
/// DesignOptPy `plot_classifier_training_data_2d` for every case of the reference vector: Boolean, numeric, and
/// text labels, with the default and with an explicit positive class, and numeric labels without rows. The
/// two-column rows of the file get a zero third coordinate.
/// Tolerance: exact (positions, row order, and texts).
///
/// Regression: every nonzero or nonempty label drawn as accepted, a wrong default class, a wrong rejected text,
/// or an empty training set that fails in the default-class step.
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

/// The two-dimensional training figure names both groups and the support vectors in its legend and counts the
/// training rows only. Without support vectors, the legend has no support-vector key. Fixture: three samples with
/// Boolean labels and one support vector at a training row.
///
/// Regression: a missing support-vector overlay or key, or support vectors counted as training samples.
#[test]
fn training_svg_names_groups_and_support_vectors() -> Result<()> {
    let samples = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let support = array![[1.0, 0.0]];
    let labels = ClassLabels::Boolean {
        labels: &[false, true, true],
        positive_class: None,
    };
    let options = PlotOptions::default();
    let plot = classifier_training_svg(samples.view(), labels, Some(support.view()), &options)?;
    parse(&plot.svg);
    assert_eq!((plot.plotted, plot.skipped), (3, 0));
    for text in [
        "accepted (label: true)",
        "rejected (label: false)",
        "support vector",
        "training samples shown: 3; omitted as nonfinite: 0",
    ] {
        assert!(plot.svg.contains(text), "{text}");
    }
    let plain = classifier_training_svg(samples.view(), labels, None, &options)?;
    assert!(!plain.svg.contains("support vector"));
    Ok(())
}

/// Labels and positive classes outside the contract return `InvalidInput` with the shared texts: a text class
/// that equals no label, a NaN label, and a label count other than the row count.
///
/// Regression: silent empty groups or labels assigned to the wrong rows.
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

/// Write a value with three significant digits, as the panel titles do for the values of the fixtures
/// (magnitudes from 0.001 to below 100000; a minus sign is U+2212).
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

/// The per-fold figure of the reference vector draws one panel per fold, in fold order, with the rows of that
/// fold and the metrics of that fold in its title: `fold k: R² = <r>, RMSE = <e>`, where the NaN coefficient of
/// fold 2 reads `unavailable`. A missing fold record reads `unavailable` for both metrics.
/// Tolerance: exact counts; the metric texts are the file values with three significant digits.
///
/// Regression: folds pooled into one panel, rows of another fold in a panel, or a title with the metrics of
/// another fold or of the pooled result.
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
            "fold {}: R² = {r_text}, RMSE = {}",
            fold + 1,
            three_digits(tagged_number(&wanted["rmse"]))
        );
        assert!(panel.contains(&title), "missing title {title}");
        let markers = panel.matches("<circle").count();
        assert_eq!(
            markers,
            wanted["points"].as_u64().expect("points") as usize,
            "fold {fold}"
        );
    }
    // A fold without a metric record reads unavailable for both metrics.
    let missing = [fold_views[0], None, fold_views[2]];
    let plot = cross_validation_svg(
        &CrossValidationData {
            fold_metrics: &missing,
            ..data
        },
        &options,
    )?;
    assert!(
        plot.svg
            .contains("fold 2: R² = unavailable, RMSE = unavailable")
    );
    Ok(())
}

/// With metric titles, the per-fold layout needs one metric record per fold: two records for three folds are
/// an input error with the shared text. Without metric titles, the same data draw.
///
/// Regression: titles indexed past the fold metrics, or a title with the metrics of another fold.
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

/// The default pooled layout draws one panel per measure with all rows and the pooled metrics in its title.
/// With residual panels, each row counts once in its comparison panel and once in its residual panel, and a
/// residual that overflows `f64` (prediction `-1e308` against observation `1e308`) is omitted and counted.
///
/// Regression: a changed default layout, fold metrics in a pooled title, residual markers left out of the
/// counts, or an overflowing residual drawn at an infinite position.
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
    assert!(drawn[0].contains("R² = 0.75, RMSE = 0.5"));
    assert!(drawn[1].contains("R² = 0.25, RMSE = 2"));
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

/// `max_points` bounds the drawn markers, the count that `plotted` reports. Fixture: one measure with residual
/// panels and two rows; the first row (observation `1e308`, prediction `-1e308`) draws its comparison marker
/// but omits its residual, because the error overflows `f64`, and the second row draws both markers. So
/// `max_points = 3` draws the figure and `max_points = 2` is an input error with the shared text.
///
/// Regression: a budget that counted the omitted residual marker and rejected a figure within `max_points`.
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
    assert_eq!((plot.plotted, plot.skipped), (3, 1));
    let result = cross_validation_svg(&data, &options(2));
    assert!(
        matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == "cross-validation markers over all panels exceed max_points"),
        "{result:?}"
    );
    Ok(())
}
