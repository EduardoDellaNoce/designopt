//! Private tests of the room beside the box of a 3D scene view: long axis names beside the box
//! stay inside the figure, and left of the data area on the side of a color key, measured with
//! the text width estimate of the crate; making that room never enlarges the box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Camera3d, Point3d, Scene3d, SceneLegendEntry, SceneRenderExtras, SceneSymbol, render_scene,
    scene3d_svg,
};
use crate::frame::{ColorMap, Colorbar, text_width};
use crate::style::{FigureColumn, FigureShape, GRID_DARK, item_color};
use crate::{Axis, PlotOptions};

/// The axis names of the propeller views of the UAV example.
const LONG_NAMES: [&str; 3] = ["Diameter [inch]", "Pitch [inch]", "Mass of four [g]"];

/// Return a scene of eight points at the corners of the box [5, 15] x [2, 12] x [30, 260].
fn corner_scene() -> Scene3d {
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
    Scene3d {
        points,
        ..Scene3d::default()
    }
}

/// Return a camera at `azimuth` and `elevation` degrees with each axis normalized separately and
/// the axis names `names`.
fn camera(azimuth: f64, elevation: f64, names: [&str; 3]) -> Camera3d {
    Camera3d {
        azimuth,
        elevation,
        normalize_axes: true,
        axis_labels: names.map(String::from),
    }
}

/// Return the left and right ends of the text element whose content is `text`, from its `x`, its
/// `font-size`, its `text-anchor`, and the crate's text width estimate, or `None` when the view
/// draws no such text (an axis whose box edge is shorter than 40 pixels gets no name).
fn text_span(svg: &str, text: &str) -> Option<(f64, f64)> {
    let end = svg.find(&format!(">{text}</text>"))?;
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
    Some(match attribute("text-anchor").unwrap_or("start") {
        "end" => (x - width, x),
        "middle" => (x - width / 2.0, x + width / 2.0),
        _ => (x, x + width),
    })
}

/// Return the number written after `name="` in the first `<rect` of the data clip path.
fn data_area(svg: &str, name: &str) -> f64 {
    let (_, clip) = svg
        .split_once("<clipPath id=\"data\"><rect")
        .expect("data clip path");
    let (_, rest) = clip.split_once(&format!(" {name}=\"")).expect("attribute");
    rest.split_once('"')
        .expect("value")
        .0
        .parse()
        .expect("number")
}

/// Return the screen width of the drawn box: the extent of the x coordinates of the grey path of
/// its twelve edges.
fn box_width(svg: &str) -> f64 {
    let tail = format!("\" stroke=\"{GRID_DARK}\" stroke-width=\"0.8\"");
    let end = svg.find(&tail).expect("box edges");
    let start = svg[..end].rfind("d=\"").expect("path data") + 3;
    let xs: Vec<f64> = svg[start..end]
        .split(['M', 'L'])
        .filter(|point| !point.is_empty())
        .map(|point| point.split(',').next().unwrap().parse().unwrap())
        .collect();
    xs.iter().copied().fold(f64::MIN, f64::max) - xs.iter().copied().fold(f64::MAX, f64::min)
}

/// In a square 480 x 480 view at the default text sizes, the axis name "Mass of four [g]" beside
/// the box lies inside the figure, and so do the two other axis names.
///
/// Fixture: the default camera angles (azimuth 35 degrees, elevation 25 degrees) with each axis
/// normalized separately, the axis names "Diameter [inch]", "Pitch [inch]", and "Mass of four [g]",
/// the points of [`corner_scene`], a title, and a legend of seven entries, as the propeller
/// assignment views of the UAV example have. The vertical axis runs up the screen, so its name
/// sits left of the leftmost box edge, with the end anchor.
/// Expected: every axis name spans a part of [0, 480] by the crate's text width estimate.
///
/// Regression: the room beside the box came from the text heights (58 pixels at the default
/// sizes), so the 115-pixel name "Mass of four [g]" began about 35 pixels left of the figure edge
/// and was cut off.
#[test]
fn long_axis_name_beside_the_box_stays_inside_a_square_view() {
    let legend = (0..7)
        .map(|index| SceneLegendEntry {
            label: format!("Group {}: products", index + 1),
            color: item_color(index),
            symbol: SceneSymbol::Line,
        })
        .collect();
    let scene = Scene3d {
        legend,
        title: "propeller, Box-shaped: groups [1, 2, 3, 4, 5]".into(),
        ..corner_scene()
    };
    let camera = camera(35.0, 25.0, LONG_NAMES);
    let options = PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    let svg = scene3d_svg(&scene, &camera, &options).unwrap().svg;
    for name in LONG_NAMES {
        let (left, right) = text_span(&svg, name).expect("axis name drawn");
        assert!(
            left >= 0.0 && right <= 480.0,
            "the axis name {name:?} spans [{left:.1}, {right:.1}], outside [0, 480]"
        );
    }
}

/// When a view makes room for long axis names, every drawn name lies inside the figure, and left
/// of the data area on the side of a color key; and the box is never wider than in the first
/// layout.
///
/// Fixture: the points of [`corner_scene`] with each axis normalized separately, the default text
/// sizes, no title, and no legend, in three cases: (A) a 320 x 480 view at azimuth 35 degrees and
/// elevation 25 degrees; (B) a 320 x 480 view at azimuth 300 degrees and elevation 70 degrees;
/// (C) a 480 x 480 view at azimuth 35 degrees and elevation 25 degrees with a diverging color key
/// for responses in [-1, 2], as a truss diagnostic draws it. Each case draws the names of
/// [`LONG_NAMES`] and, for reference, the one-letter names "x", "y", and "z". The first layout does
/// not read the names, and the one-letter names fit, so the reference view keeps the first layout.
/// Expected: each drawn long name spans a part of [0, width], and with the color key it ends at
/// or left of the data area; the box of the long-name view is at most as wide as the box of the
/// reference view, within 0.01 pixel (the path of the box edges writes its coordinates with two
/// decimals, so a moved box of one scale can measure 0.01 pixel wider). The reference text keeps
/// 8 pixels from the figure edges.
///
/// Regression: the second layout passed its ranges to the canvas, which chose its own, larger
/// scale. A name that the measurement left out, because its box edge was shorter than 40 pixels
/// at the measured scale, came back past the figure edge (case A: "Diameter [inch]" spanned
/// [297, 410] in a 320-pixel figure) or over the color key (case C), and in case B the box grew.
#[test]
fn room_for_long_axis_names_never_enlarges_the_box() {
    let key = Colorbar {
        axis: Axis {
            low: -1.0,
            high: 2.0,
        },
        label: "response".into(),
        map: ColorMap::Diverging,
        integer: false,
        data: Some((-1.0, 2.0)),
        bands: None,
    };
    let narrow = PlotOptions {
        width: 320,
        height: 480,
        ..PlotOptions::default()
    };
    let square = PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    let cases = [
        ("A", 35.0, 25.0, &narrow, None),
        ("B", 300.0, 70.0, &narrow, None),
        ("C", 35.0, 25.0, &square, Some(key)),
    ];
    for (case, azimuth, elevation, options, colorbar) in cases {
        let draw = |names: [&str; 3]| {
            let extras = SceneRenderExtras {
                colorbar: colorbar.clone(),
                ..SceneRenderExtras::default()
            };
            render_scene(
                &corner_scene(),
                &camera(azimuth, elevation, names),
                options,
                extras,
            )
            .unwrap()
            .svg
        };
        let width = f64::from(options.width);
        let reference = draw(["x", "y", "z"]);
        for name in ["x", "y", "z"] {
            if let Some((left, right)) = text_span(&reference, name) {
                assert!(
                    left >= 8.0 && right <= width - 8.0,
                    "case {case}: the reference name {name:?} does not fit"
                );
            }
        }
        let svg = draw(LONG_NAMES);
        let right_limit = if colorbar.is_some() {
            data_area(&svg, "x") + data_area(&svg, "width")
        } else {
            width
        };
        for name in LONG_NAMES {
            if let Some((left, right)) = text_span(&svg, name) {
                assert!(
                    left >= 0.0 && right <= right_limit,
                    "case {case}: the axis name {name:?} spans [{left:.2}, {right:.2}], \
                     outside [0, {right_limit:.2}]"
                );
            }
        }
        assert!(
            box_width(&svg) <= box_width(&reference) + 0.01 + 1e-9,
            "case {case}: the box grew from {:.2} to {:.2} pixels",
            box_width(&reference),
            box_width(&svg)
        );
    }
}
