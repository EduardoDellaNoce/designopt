//! Private test of the room beside the box of a 3D scene view: a long axis name beside the box
//! stays inside the figure, measured with the text width estimate of the crate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Camera3d, Point3d, Scene3d, SceneLegendEntry, SceneSymbol, scene3d_svg};
use crate::PlotOptions;
use crate::frame::text_width;
use crate::style::{FigureColumn, FigureShape, item_color};

/// Return the left and right ends of the text element whose content is `text`, from its `x`, its
/// `font-size`, its `text-anchor`, and the crate's text width estimate.
fn text_span(svg: &str, text: &str) -> (f64, f64) {
    let end = svg
        .find(&format!(">{text}</text>"))
        .unwrap_or_else(|| panic!("no text element {text:?}"));
    let start = svg[..end].rfind("<text ").expect("text element start");
    let tag = &svg[start..end];
    let attribute = |name: &str| {
        let (_, rest) = tag.split_once(&format!(" {name}=\""))?;
        rest.split_once('"').map(|(value, _)| value)
    };
    let x: f64 = attribute("x").expect("x").parse().expect("number");
    let size: f64 = attribute("font-size")
        .expect("font-size")
        .parse()
        .expect("number");
    let width = text_width(text, size);
    match attribute("text-anchor").unwrap_or("start") {
        "end" => (x - width, x),
        "middle" => (x - width / 2.0, x + width / 2.0),
        _ => (x, x + width),
    }
}

/// In a square 480 x 480 view at the default text sizes, the axis name "Mass of four [g]" beside
/// the box lies inside the figure, and so do the two other axis names.
///
/// Fixture: the default camera (azimuth 35 degrees, elevation 25 degrees) with each axis
/// normalized separately, the axis names "Diameter [inch]", "Pitch [inch]", and "Mass of four [g]",
/// eight points at the corners of the box [5, 15] x [2, 12] x [30, 260], a title, and a legend of
/// seven entries, as the propeller assignment views of the UAV example have. The vertical axis
/// runs up the screen, so its name sits left of the leftmost box edge, with the end anchor.
/// Expected: every axis name spans a part of [0, 480] by the crate's text width estimate.
///
/// Regression: the room beside the box came from the text heights (58 pixels at the default
/// sizes), so the 115-pixel name "Mass of four [g]" began about 35 pixels left of the figure edge
/// and was cut off.
#[test]
fn long_axis_name_beside_the_box_stays_inside_a_square_view() {
    let points = (0..8)
        .map(|corner| Point3d {
            position: [
                if corner & 1 == 1 { 15.0 } else { 5.0 },
                if corner & 2 == 2 { 12.0 } else { 2.0 },
                if corner & 4 == 4 { 260.0 } else { 30.0 },
            ],
            color: item_color(corner),
            radius: 4.0,
        })
        .collect();
    let legend = (0..7)
        .map(|index| SceneLegendEntry {
            label: format!("Group {}: products", index + 1),
            color: item_color(index),
            symbol: SceneSymbol::Line,
        })
        .collect();
    let scene = Scene3d {
        points,
        legend,
        title: "propeller, Box-shaped: groups [1, 2, 3, 4, 5]".into(),
        ..Scene3d::default()
    };
    let camera = Camera3d {
        normalize_axes: true,
        axis_labels: [
            "Diameter [inch]".into(),
            "Pitch [inch]".into(),
            "Mass of four [g]".into(),
        ],
        ..Camera3d::default()
    };
    let options = PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    let svg = scene3d_svg(&scene, &camera, &options).unwrap().svg;
    for name in &camera.axis_labels {
        let (left, right) = text_span(&svg, name);
        assert!(
            left >= 0.0 && right <= 480.0,
            "the axis name {name:?} spans [{left:.1}, {right:.1}], outside [0, 480]"
        );
    }
}
