//! Protect the zoom caption of the static population view against raw TeX and clipped lines.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::fonts::text_width;
use crate::style::TEXT;
use crate::{
    FigureOptions, PopulationFrame, PopulationProgressData, PopulationProgressOptions,
    population_progress_svg,
};
use ndarray::array;

/// A narrow population figure draws its zoom caption as TeX markup, wrapped inside the figure.
#[test]
fn narrow_zoom_caption_is_markup_inside_the_figure() {
    let current = array![[0.2, 0.3], [0.25, 0.35]];
    let next = array![[0.5, 0.6]];
    let frames = [PopulationFrame {
        iteration: 1,
        current: current.view(),
        next: next.view(),
    }];
    let initial = array![[0.2, 0.3], [0.4, 0.5]];
    let (lower, upper) = (array![0.0, 0.0], array![1.0, 1.0]);
    let data = PopulationProgressData {
        frames: &frames,
        initial_population: initial.view(),
        lower: lower.view(),
        upper: upper.view(),
        method: "Population",
        contour: None,
    };
    // A large note size makes the one-line caption wider than the figure.
    let figure = FigureOptions {
        width: 340,
        height: 350,
        legend_font_size: 24.0,
        ..FigureOptions::default()
    };
    let svg = population_progress_svg(&data, None, &PopulationProgressOptions::default(), &figure)
        .unwrap()
        .svg;
    let width: f64 = svg
        .split("width=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .unwrap()
        .parse()
        .unwrap();
    // The caption lines are the centered texts at the note size in the text color.
    let marker = format!("<text x=\"{:.1}\" y=\"", width / 2.0);
    let lines: Vec<&str> = svg
        .split(marker.as_str())
        .skip(1)
        .filter_map(|text| {
            let (tag, rest) = text.split_once('>')?;
            (tag.contains("font-size=\"24\"") && tag.contains(&format!("fill=\"{TEXT}\"")))
                .then(|| rest.split("</text>").next().unwrap_or(""))
        })
        .collect();
    assert!(
        lines.len() >= 2,
        "the zoom caption does not wrap: {lines:?}"
    );
    assert!(lines[0].starts_with("axes zoomed"), "{lines:?}");
    for line in &lines {
        assert!(!line.contains('$'), "raw TeX in the caption line {line}");
        let drawn = text_width(line, 24.0);
        assert!(
            drawn <= width,
            "caption line {line} is {drawn} px in {width} px"
        );
    }
}
