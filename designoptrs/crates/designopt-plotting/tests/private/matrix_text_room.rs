//! Private tests of the room that scatter-matrix panels keep for their text.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{MatrixLayout, MatrixPairs, scatter_matrix_svg};
use crate::fonts::text_width;
use crate::{AxesOptions, FigureOptions};
use ndarray::{Array2, array};

/// Return the numeric attribute `name` of the first tag in `tag`, which may start at an attribute.
fn attribute(tag: &str, name: &str) -> f64 {
    let tag = format!(" {tag}");
    let key = format!(" {name}=\"");
    let value = &tag[tag.find(&key).expect("the attribute") + key.len()..];
    value[..value.find('"').expect("a closing quote")]
        .parse()
        .expect("a number")
}

/// Return each nested panel of a matrix as (viewport width, viewport height, content).
fn panels(svg: &str) -> Vec<(f64, f64, &str)> {
    svg.split("<svg x=\"")
        .skip(1)
        .map(|panel| {
            let panel = &panel[..panel.find("</svg>").expect("a panel end")];
            let root = &panel[..panel.find('>').expect("a root tag")];
            (attribute(root, "width"), attribute(root, "height"), panel)
        })
        .collect()
}

/// Return the text elements of `content` as (opening tag, text).
fn texts(content: &str) -> Vec<(&str, &str)> {
    content
        .split("<text ")
        .skip(1)
        .map(|text| {
            let (tag, rest) = text.split_once('>').expect("a closed tag");
            (tag, &rest[..rest.find('<').expect("a text end")])
        })
        .collect()
}

/// Draw a lower-triangle matrix of `samples` with the tick-label size `axes`.
fn lower_triangle(samples: &Array2<f64>, axes: f64) -> String {
    scatter_matrix_svg(
        samples.view(),
        &["a".into(), "b".into()],
        None,
        None,
        &MatrixLayout {
            pairs: MatrixPairs::LowerTriangle,
            measure_count: 0,
        },
        &FigureOptions {
            axes_font_size: axes,
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )
    .unwrap()
    .svg
}

/// Long horizontal tick labels, with their minus signs, stay whole inside every matrix panel.
#[test]
fn matrix_tick_labels_stay_inside_their_panels() {
    let samples = array![
        [-12345.01, -12345.01],
        [-12345.005, -12345.005],
        [-12345.0, -12345.0]
    ];
    let axes = FigureOptions::default().axes_font_size;
    let svg = lower_triangle(&samples, axes);
    let mut checked = 0;
    for (width, _, content) in panels(&svg) {
        for (tag, label) in texts(content) {
            if !tag.ends_with("text-anchor=\"middle\"") || !label.starts_with('−') {
                continue;
            }
            let x = attribute(tag, "x");
            let half = text_width(label, axes) / 2.0;
            assert!(
                x - half >= 0.0 && x + half <= width,
                "{label} at {x} in {width}"
            );
            checked += 1;
        }
    }
    assert!(checked >= 4, "{checked} labels");
}

/// The count label 0 of the first lower-triangle histogram stays inside its panel at a large
/// tick-label size.
#[test]
fn first_histogram_count_labels_stay_inside_their_panel() {
    let axes = 56.0;
    let svg = lower_triangle(&array![[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], axes);
    let (_, height, content) = panels(&svg)
        .into_iter()
        .find(|panel| panel.2.contains("class=\"count-scale\""))
        .expect("a count scale");
    let scale = &content[content.find("class=\"count-scale\"").unwrap()..];
    let labels = texts(&scale[..scale.find("</g>").unwrap()]);
    assert_eq!(labels.len(), 2);
    for (tag, _) in labels {
        // Digits reach about 0.7 of the size above their baseline and nothing below it.
        let baseline = attribute(tag, "y");
        assert!(
            baseline - 0.75 * axes >= 0.0 && baseline + 0.1 * axes <= height,
            "{baseline} in {height}"
        );
    }
}
