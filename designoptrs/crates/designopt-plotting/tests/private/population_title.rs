//! Protect the title of the population view against clipping in a narrow figure.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::fonts::text_width;
use crate::{
    FigureOptions, PopulationFrame, PopulationProgressData, PopulationProgressOptions,
    population_progress_svg,
};
use ndarray::array;

/// Return the root width and height of `svg` and its text lines at the font size `size`.
fn size_and_lines(svg: &str, size: f64) -> ((f64, f64), Vec<String>) {
    let number = |key: &str| -> f64 {
        svg.split(&format!("{key}=\""))
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .unwrap()
            .parse()
            .unwrap()
    };
    let lines = svg
        .split("<text ")
        .skip(1)
        .filter_map(|text| {
            let (tag, rest) = text.split_once('>')?;
            (tag.contains(&format!("font-size=\"{size}\"")))
                .then(|| rest.split("</text>").next().unwrap_or("").to_string())
        })
        .collect();
    ((number("width"), number("height")), lines)
}

/// Narrow animation frames wrap the title inside the figure and keep one size.
#[test]
fn narrow_population_frames_wrap_the_title_and_keep_one_size() {
    let current = array![[0.2, 0.3], [0.4, 0.5]];
    let next = array![[0.5, 0.6], [0.3, 0.2]];
    // The second iteration number is longer, so its title can take more lines.
    let frames = [1, 123_456_789].map(|iteration| PopulationFrame {
        iteration,
        current: current.view(),
        next: next.view(),
    });
    let (lower, upper) = (array![0.0, 0.0], array![1.0, 1.0]);
    let data = PopulationProgressData {
        frames: &frames,
        initial_population: current.view(),
        lower: lower.view(),
        upper: upper.view(),
        method: "Differential evolution",
        contour: None,
    };
    let figure = FigureOptions {
        width: 340,
        height: 350,
        ..FigureOptions::default()
    };
    let title_size = figure.text().title;
    let mut sizes = Vec::new();
    for frame in 0..frames.len() {
        let svg = population_progress_svg(
            &data,
            Some(frame),
            &PopulationProgressOptions::default(),
            &figure,
        )
        .unwrap()
        .svg;
        let (size, lines) = size_and_lines(&svg, title_size);
        assert!(lines.len() >= 2, "the title does not wrap: {lines:?}");
        assert!(lines[0].starts_with("Differential evolution"), "{lines:?}");
        for line in &lines {
            let drawn = text_width(line, title_size);
            assert!(
                drawn <= size.0,
                "title line {line} is {drawn} px in {} px",
                size.0
            );
        }
        sizes.push(size);
    }
    assert_eq!(sizes[0], sizes[1], "the frames differ in size");
}
