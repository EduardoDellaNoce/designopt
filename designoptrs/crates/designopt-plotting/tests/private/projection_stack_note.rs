//! Private tests of the stack note of the final marker in projection panels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::fonts::text_width;
use crate::{
    FigureOptions, ScalarizedObjectiveData, ScalarizedObjectivePlotOptions,
    scalarized_objectives_svg,
};
use ndarray::array;

/// Return the numeric attribute `name` of the first tag in `tag`, which may start at an attribute.
fn attribute(tag: &str, name: &str) -> f64 {
    let tag = format!(" {tag}");
    let key = format!(" {name}=\"");
    let value = &tag[tag.find(&key).expect("the attribute") + key.len()..];
    value[..value.find('"').expect("a closing quote")]
        .parse()
        .expect("a number")
}

/// Every line of a stack note takes the legend size and lies inside the data area of its narrow
/// projection panel.
#[test]
fn stack_note_lines_stay_inside_the_data_area() {
    // The final design repeats three earlier records, so each projection writes the note.
    let base = array![
        [1.0, 1.0, 1.0],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0]
    ];
    let figure = FigureOptions {
        legend_font_size: 1.2 * FigureOptions::default().legend_font_size,
        ..FigureOptions::default()
    };
    let svg = scalarized_objectives_svg(
        &ScalarizedObjectiveData {
            iterations: &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            base_objectives: base.view(),
            scalar_objectives: &[3.0, 1.5, 0.0, 0.0, 0.0, 0.0],
        },
        &ScalarizedObjectivePlotOptions::default(),
        &figure,
    )
    .unwrap()
    .svg;
    let mut notes = 0;
    for panel in svg.split("<svg x=\"").skip(1) {
        let Some(at) = panel.find("class=\"final-stack-note\"") else {
            continue;
        };
        let clip = &panel[panel.find("-data\"><rect ").expect("a data clip")..];
        let [left, top, width, height] = ["x", "y", "width", "height"].map(|n| attribute(clip, n));
        let note = &panel[at..at + panel[at..].find("</g>").unwrap()];
        for text in note.split("<text ").skip(1) {
            let (tag, rest) = text.split_once('>').unwrap();
            let line = &rest[..rest.find('<').unwrap()];
            let (x, y, size) = (
                attribute(tag, "x"),
                attribute(tag, "y"),
                attribute(tag, "font-size"),
            );
            assert_eq!(size, figure.legend_font_size, "{line:?}");
            let half = text_width(line, size) / 2.0;
            assert!(
                x - half >= left
                    && x + half <= left + width
                    && y - 0.75 * size >= top
                    && y + 0.25 * size <= top + height,
                "{line:?} at ({x}, {y}) in {left}, {top}, {width}, {height}"
            );
        }
        notes += 1;
    }
    assert_eq!(notes, 3);
}
