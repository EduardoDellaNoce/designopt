//! Protect the arrow multipliers and the local window of the gradient progress view against the
//! DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{GradientProgressData, GradientStep, frame_arrow_scales, frame_geometry, full_limits};
use crate::svg_elements;
use ndarray::Array1;
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of the crate.
fn vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode one number, including the nonfinite tags of the plan files.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("not a number: {other:?}"),
    }
}

/// Decode a list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Assert relative agreement within `1e-12` (absolute for values below 1).
fn close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{what}: {actual} versus {expected}"
    );
}

/// Automatic arrow scales and local-window limits match the reference vectors.
#[test]
fn automatic_arrow_scales_match_reference_vectors() {
    let file = vectors("G126-gradient-arrow-scales.json");
    for case in file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let arrow_scale = case["arrow_scale"].as_f64();
        if case["kind"] == "arrow_scales" {
            let (gradient, direction) = frame_arrow_scales(
                arrow_scale,
                &numbers(&case["step"]),
                [
                    &numbers(&case["gradient"]),
                    &numbers(&case["search_direction"]),
                ],
                &numbers(&case["bound_spans"]),
            );
            close(gradient, number(&case["gradient_scale"]), name);
            close(direction, number(&case["direction_scale"]), name);
            continue;
        }
        let arrays: Vec<[Array1<f64>; 4]> = case["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|step| {
                ["starting_point", "point", "gradient", "search_direction"]
                    .map(|key| Array1::from(numbers(&step[key])))
            })
            .collect();
        let steps: Vec<GradientStep<'_>> = case["steps"]
            .as_array()
            .unwrap()
            .iter()
            .zip(&arrays)
            .map(|(step, [start, point, gradient, direction])| GradientStep {
                iteration: step["iteration"].as_u64().unwrap() as usize,
                starting_point: start.view(),
                point: point.view(),
                gradient: gradient.view(),
                search_direction: direction.view(),
            })
            .collect();
        let (initial, lower, upper) = (
            Array1::from(numbers(&case["initial_point"])),
            Array1::from(numbers(&case["lower"])),
            Array1::from(numbers(&case["upper"])),
        );
        let data = GradientProgressData {
            initial_point: initial.view(),
            steps: &steps,
            lower: lower.view(),
            upper: upper.view(),
            contour: None,
        };
        let limits = full_limits(
            &data,
            case["use_design_space_as_axis_limits"].as_bool().unwrap(),
        )
        .unwrap();
        let spans: Vec<f64> = limits.iter().map(|(low, high)| high - low).collect();
        for frame in case["frames"].as_array().unwrap() {
            let k = frame["frame"].as_u64().unwrap() as usize;
            let geometry = frame_geometry(&data, arrow_scale, &spans, k);
            for (c, expected) in frame["limits"].as_array().unwrap().iter().enumerate() {
                let expected = numbers(expected);
                let what = format!("{name}, frame {k}, coordinate {c}");
                close(geometry.center[c] - geometry.half, expected[0], &what);
                close(geometry.center[c] + geometry.half, expected[1], &what);
            }
        }
    }
}

/// The leader label of the local view stays inside the data area of the whole-space panel.
#[test]
fn local_view_label_stays_inside_the_data_area() {
    use crate::style::{FigureColumn, FigureShape};
    let rows = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]];
    let row = |k: usize| Array1::from(rows[k].to_vec());
    let owned: Vec<[Array1<f64>; 4]> = (0..3)
        .map(|k| {
            let (start, end) = (row(k), row(k + 1));
            [start.clone(), end.clone(), &start - &end, &end - &start]
        })
        .collect();
    let steps: Vec<GradientStep<'_>> = owned
        .iter()
        .enumerate()
        .map(|(k, [start, end, gradient, direction])| GradientStep {
            iteration: k + 1,
            starting_point: start.view(),
            point: end.view(),
            gradient: gradient.view(),
            search_direction: direction.view(),
        })
        .collect();
    let (initial, lower, upper) = (
        row(0),
        Array1::from_elem(2, -1.0),
        Array1::from_elem(2, 3.0),
    );
    let data = GradientProgressData {
        initial_point: initial.view(),
        steps: &steps,
        lower: lower.view(),
        upper: upper.view(),
        contour: None,
    };
    for column in [FigureColumn::Full, FigureColumn::Single] {
        let figure = crate::FigureOptions::with_shape(FigureShape::GoldenLandscape, column);
        let plot = super::gradient_progress_svg(
            &data,
            Some(0),
            &super::GradientProgressOptions::default(),
            &figure,
        )
        .unwrap();
        let elements = svg_elements::elements(&plot.svg);
        let label = elements
            .iter()
            .position(|e| e.name == "text" && e.markup.starts_with("local view ("))
            .unwrap();
        // The data area of the label's panel: the last clipping rectangle before the label.
        let clip = elements[..label]
            .iter()
            .rev()
            .find(|e| e.name == "rect" && e.parent.is_some_and(|p| elements[p].name == "clipPath"))
            .unwrap();
        let text = &elements[label];
        let size = text.number("font-size");
        let length = crate::fonts::text_width(&text.markup, size);
        let anchor = text
            .attributes
            .get("text-anchor")
            .map_or("start", String::as_str);
        let left = text.number("x")
            - match anchor {
                "middle" => length / 2.0,
                "end" => length,
                _ => 0.0,
            };
        let baseline = text.number("y");
        let (x, y) = (clip.number("x"), clip.number("y"));
        let (width, height) = (clip.number("width"), clip.number("height"));
        assert!(
            left >= x && left + length <= x + width,
            "{column:?}: label spans [{left:.2}, {:.2}], data area [{x:.2}, {:.2}]",
            left + length,
            x + width
        );
        // The ascent is about 0.8 and the descent about 0.25 of the font size.
        assert!(
            baseline - 0.8 * size >= y && baseline + 0.25 * size <= y + height,
            "{column:?}: label baseline {baseline:.2} outside [{y:.2}, {:.2}]",
            y + height
        );
    }
}
