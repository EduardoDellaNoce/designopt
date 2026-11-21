//! Protect the section figure of a model: its queries, its validation, its band, and its prediction check.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    DesignOptError, Result, SectionPlotOptions, SectionPrediction, surrogate_sections_svg,
};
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
