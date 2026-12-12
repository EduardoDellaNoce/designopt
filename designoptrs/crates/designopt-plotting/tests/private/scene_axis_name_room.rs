//! Room for the axis names of a 3D scene: inside the figure, off the color key, and apart.
//! Making that room never enlarges the box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Camera3d, PANE_FILLS, Point3d, PointRole, Scene3d, SceneLegendEntry, SceneMarker,
    SceneRenderExtras, SceneSymbol, boxes_cross, render_scene, scene3d_svg, text_box,
};
use crate::fonts::text_width;
use crate::frame::{ColorMap, Colorbar};
use crate::style::{AXIS, FigureColumn, FigureShape, item_color};
use crate::{AxesOptions, Axis, FigureOptions, TrussData, TrussPlotOptions, truss_diagnostic_svg};
use ndarray::Array2;

/// The axis names of the propeller views of the UAV example.
const LONG_NAMES: [&str; 3] = ["Diameter [inch]", "Pitch [inch]", "Mass of four [g]"];

/// [`LONG_NAMES`] with a longer name of the vertical axis, about 13 em on one line.
const LONGER_NAMES: [&str; 3] = [
    "Diameter [inch]",
    "Pitch [inch]",
    "Mass of all four propellers [g]",
];

/// The figure sizes of the project's 3D views: square, two UAV grid panels, and landscape.
const PROJECT_SIZES: [(u32, u32); 4] = [(480, 480), (420, 460), (420, 360), (640, 396)];

/// Return the corners of [5, 15] x [2, 12] x [30, 260]; bit `i` of `c` picks the high end of `i`.
fn corners() -> Vec<[f64; 3]> {
    (0..8)
        .map(|corner| {
            [
                if corner & 1 == 1 { 15.0 } else { 5.0 },
                if corner & 2 == 2 { 12.0 } else { 2.0 },
                if corner & 4 == 4 { 260.0 } else { 30.0 },
            ]
        })
        .collect()
}

/// Return a scene of eight points at the corners of [`corners`].
fn corner_scene() -> Scene3d {
    let points = corners()
        .into_iter()
        .enumerate()
        .map(|(corner, position)| Point3d {
            position,
            color: item_color(corner),
            radius: 4.0,
            opacity: 1.0,
            marker: SceneMarker::Disc,
            role: PointRole::Design,
        })
        .collect();
    Scene3d {
        points,
        ..Scene3d::default()
    }
}

/// Return a camera at the given angles with each axis normalized separately and the given names.
fn camera(azimuth: f64, elevation: f64, names: [&str; 3]) -> Camera3d {
    Camera3d {
        azimuth,
        elevation,
        normalize_axes: true,
        axis_labels: names.map(String::from),
        ..Camera3d::default()
    }
}

/// Return the SVG of [`corner_scene`] at the given size and angles, without a color key.
fn plain_view(width: u32, height: u32, azimuth: f64, elevation: f64, names: [&str; 3]) -> String {
    let options = FigureOptions {
        width,
        height,
        ..FigureOptions::default()
    };
    render_scene(
        &corner_scene(),
        &camera(azimuth, elevation, names),
        &options,
        &AxesOptions::default(),
        SceneRenderExtras::default(),
    )
    .unwrap()
    .svg
}

/// Return a truss diagnostic of the corners with a diverging key; `None` keeps the default title.
fn truss_view(
    width: u32,
    height: u32,
    azimuth: f64,
    elevation: f64,
    names: [&str; 3],
    key_title: Option<&str>,
) -> String {
    let corners = corners();
    let nodes = Array2::from_shape_fn((8, 3), |(row, column)| corners[row][column]);
    let data = TrussData {
        node_positions: nodes.view(),
        connectivity: &[[0, 7], [1, 6]],
        cross_section_areas: None,
        element_response: Some(&[-1.0, 2.0]),
        node_displacements: None,
    };
    let mut style = TrussPlotOptions {
        camera: Some(camera(azimuth, elevation, names)),
        ..TrussPlotOptions::default()
    };
    if let Some(title) = key_title {
        style.response_label = title.into();
    }
    let options = FigureOptions {
        width,
        height,
        ..FigureOptions::default()
    };
    truss_diagnostic_svg(&data, &style, &options, &AxesOptions::default())
        .unwrap()
        .svg
}

/// Return the number written after ` name="` in `tag`.
fn number(tag: &str, name: &str) -> Option<f64> {
    let (_, rest) = tag.split_once(&format!(" {name}=\""))?;
    rest.split_once('"')?.0.parse().ok()
}

/// The box text of a drawn scene view, as the checks of these tests see it.
struct BoxTextBoxes {
    /// Screen boxes and texts of the axis-name lines (the texts with a `font-size`).
    names: Vec<([f64; 4], String)>,
    /// Screen boxes of the tick labels (the texts without a `font-size`, at the root size).
    ticks: Vec<[f64; 4]>,
}

/// Return the screen boxes of the box text, turned with the text when it is rotated.
fn box_text_boxes(svg: &str) -> BoxTextBoxes {
    // The box text follows the path of the axis edges and tick marks.
    let edges = format!("\" stroke=\"{AXIS}\" stroke-width=\"1\" fill=\"none\"/>");
    let start = svg.find(&edges).expect("box edges") + edges.len();
    let end = start
        + svg[start..]
            .find("<g clip-path=\"url(#data)\">")
            .expect("data group");
    let mut boxes = BoxTextBoxes {
        names: Vec::new(),
        ticks: Vec::new(),
    };
    for element in svg[start..end].split("<text ").skip(1) {
        let (tag, rest) = element.split_once('>').expect("start tag");
        // `number` finds attributes after a space; the first one follows "<text ".
        let tag = &format!(" {tag}");
        let content = &rest[..rest.find("</text>").expect("end tag")];
        let (x, y) = (number(tag, "x").unwrap(), number(tag, "y").unwrap());
        let size = number(tag, "font-size").unwrap_or(14.0);
        let width = text_width(content, size);
        let rect = if tag.contains("transform=\"rotate(-90 ") {
            let upright = text_box(x, y, width, size, "middle");
            [
                x - (y - upright[2]),
                x + (upright[3] - y),
                y - width / 2.0,
                y + width / 2.0,
            ]
        } else {
            let anchor = tag
                .split_once("text-anchor=\"")
                .and_then(|(_, rest)| rest.split_once('"'))
                .map_or("start", |(anchor, _)| anchor);
            text_box(x, y, width, size, anchor)
        };
        if tag.contains("font-size=") {
            boxes.names.push((rect, content.to_string()));
        } else {
            boxes.ticks.push(rect);
        }
    }
    boxes
}

/// Return the number written after `name="` in the first `<rect` of the data clip path.
fn data_area(svg: &str, name: &str) -> f64 {
    let (_, clip) = svg
        .split_once("<clipPath id=\"data\"><rect")
        .expect("data clip path");
    number(clip, name).expect("attribute")
}

/// Return the screen width of the box: the x extent of its back panes, which cover its outline.
fn box_width(svg: &str) -> f64 {
    let xs: Vec<f64> = PANE_FILLS
        .iter()
        .filter_map(|fill| svg.find(&format!("Z\" fill=\"{fill}\" stroke=")))
        .flat_map(|end| {
            let start = svg[..end].rfind("d=\"").expect("path data") + 3;
            svg[start..end]
                .split(['M', 'L'])
                .filter(|point| !point.is_empty())
                .map(|point| point.split(',').next().unwrap().parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(!xs.is_empty(), "box panes");
    xs.iter().copied().fold(f64::MIN, f64::max) - xs.iter().copied().fold(f64::MAX, f64::min)
}

/// Return every broken axis-name rule of `svg` as assertion text; empty when all rules hold.
fn name_faults(svg: &str, key: bool) -> Vec<String> {
    // Each name line lies inside the figure and, with a key, left of the data-area edge; no line
    // crosses a tick label or another name. Lines of one name are 1.2 sizes apart and never cross.
    // Text positions have two decimals, so a name placed flush with an edge can pass it by 0.005.
    let root = &svg[..svg.find('>').expect("root tag")];
    let (width, height) = (
        number(root, "width").unwrap(),
        number(root, "height").unwrap(),
    );
    let right_limit = if key {
        data_area(svg, "x") + data_area(svg, "width")
    } else {
        width
    };
    let boxes = box_text_boxes(svg);
    let mut faults = Vec::new();
    let shrink = |b: &[f64; 4]| [b[0] + 1e-6, b[1] - 1e-6, b[2] + 1e-6, b[3] - 1e-6];
    for (k, (name, text)) in boxes.names.iter().enumerate() {
        let [left, right, top, bottom] = *name;
        let slack = 0.005 + 1e-6;
        if left < -slack || right > right_limit + slack || top < -slack || bottom > height + slack {
            faults.push(format!(
                "{text:?} at [{left:.2}, {right:.2}] x [{top:.2}, {bottom:.2}] leaves \
                 [0, {right_limit:.2}] x [0, {height:.2}]"
            ));
        }
        if boxes
            .ticks
            .iter()
            .any(|tick| boxes_cross(&shrink(name), tick))
        {
            faults.push(format!("{text:?} crosses a tick label"));
        }
        for (other, other_text) in &boxes.names[k + 1..] {
            if boxes_cross(&shrink(name), other) {
                faults.push(format!("{text:?} crosses {other_text:?}"));
            }
        }
    }
    faults
}

/// Return whether the view `svg` draws the axis name `name`, on one line or on two lines.
fn draws_name(svg: &str, name: &str) -> bool {
    let words: Vec<String> = box_text_boxes(svg)
        .names
        .iter()
        .map(|(_, text)| text.clone())
        .collect();
    words.iter().any(|text| text == name)
        || words
            .windows(2)
            .any(|pair| format!("{} {}", pair[0], pair[1]) == name)
}

/// Return a view like the UAV propeller assignment views: 480 x 480 with a seven-entry legend.
fn assignment_view(names: [&str; 3]) -> String {
    let legend = (0..7)
        .map(|index| SceneLegendEntry {
            label: format!("Group {}: products", index + 1),
            color: item_color(index),
            symbol: SceneSymbol::Line,
            count: false,
        })
        .collect();
    let scene = Scene3d {
        legend,
        title: "propeller, Box-shaped: groups [1, 2, 3, 4, 5]".into(),
        ..corner_scene()
    };
    let options = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    scene3d_svg(
        &scene,
        &camera(35.0, 25.0, names),
        &options,
        &AxesOptions::default(),
    )
    .unwrap()
    .svg
}

/// Return the saved figure size in pixels from the root `<svg>` element.
fn saved_size(svg: &str) -> (f64, f64) {
    let root = &svg[..svg.find('>').expect("root tag")];
    (
        number(root, "width").unwrap(),
        number(root, "height").unwrap(),
    )
}

/// A long axis name beside the box stays inside a square view, as do the other names.
#[test]
fn long_axis_name_beside_the_box_stays_inside_a_square_view() {
    let svg = assignment_view(LONG_NAMES);
    for name in LONG_NAMES {
        assert!(draws_name(&svg, name), "{name:?} is not drawn");
    }
    let faults = name_faults(&svg, false);
    assert!(faults.is_empty(), "{faults:#?}");
}

/// A square view laid out again for long names keeps its requested 480 x 480 size.
#[test]
fn square_view_laid_out_again_keeps_its_requested_size() {
    let reference = assignment_view(["x", "y", "z"]);
    // The vertical name reads along its edge, so a long x name makes the view need more room.
    let svg = assignment_view([
        "Diameter of all four propellers [inch]",
        LONGER_NAMES[1],
        LONGER_NAMES[2],
    ]);
    assert!(
        box_width(&svg) < box_width(&reference) - 1.0,
        "the view is not laid out again: its box is {:.2} pixels wide, the reference box {:.2}",
        box_width(&svg),
        box_width(&reference)
    );
    assert_eq!(saved_size(&reference), (480.0, 480.0));
    assert_eq!(saved_size(&svg), (480.0, 480.0));
    let faults = name_faults(&svg, false);
    assert!(faults.is_empty(), "{faults:#?}");
}

/// Making room for long axis names keeps them clear and never widens the box.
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
    let narrow = FigureOptions {
        width: 320,
        height: 480,
        ..FigureOptions::default()
    };
    let square = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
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
                &AxesOptions::default(),
                extras,
            )
            .unwrap()
            .svg
        };
        // The one-letter names fit, so the reference keeps the first layout. Box edges have two
        // decimals, so a moved box of one scale can measure 0.01 pixel wider.
        let reference = draw(["x", "y", "z"]);
        let svg = draw(LONG_NAMES);
        for view in [&reference, &svg] {
            let faults = name_faults(view, colorbar.is_some());
            assert!(faults.is_empty(), "case {case}: {faults:#?}");
        }
        assert!(
            box_width(&svg) <= box_width(&reference) + 0.01 + 1e-9,
            "case {case}: the box grew from {:.2} to {:.2} pixels",
            box_width(&reference),
            box_width(&svg)
        );
    }
}

/// Crowded truss diagnostics keep their axis names inside and apart and draw the vertical name.
#[test]
fn crowded_truss_views_keep_their_names_inside_and_apart() {
    let cases = [
        (480, 480, 315.0, 0.0, LONG_NAMES),
        (480, 480, 45.0, 0.0, LONG_NAMES),
        (420, 460, 45.0, 0.0, LONG_NAMES),
        (420, 460, 55.0, 45.0, LONG_NAMES),
        (480, 480, 270.0, 70.0, LONGER_NAMES),
    ];
    for (width, height, azimuth, elevation, names) in cases {
        let svg = truss_view(width, height, azimuth, elevation, names, Some("response"));
        let case = format!("{width} x {height}, azimuth {azimuth}, elevation {elevation}");
        assert!(
            draws_name(&svg, names[2]),
            "{case}: the vertical axis has no name"
        );
        let faults = name_faults(&svg, true);
        assert!(faults.is_empty(), "{case}: {faults:#?}");
    }
}

/// Axis names fit at every project figure size and camera angle, with and without a color key.
#[test]
fn axis_names_fit_at_the_project_figure_sizes() {
    let mut faults = Vec::new();
    for (width, height) in PROJECT_SIZES {
        for names in [LONG_NAMES, LONGER_NAMES] {
            for elevation in [0.0, 25.0, 45.0, 70.0, 90.0] {
                for step in 0..12 {
                    let azimuth = 30.0 * f64::from(step);
                    let case = format!(
                        "{width} x {height}, azimuth {azimuth}, elevation {elevation}, {:?}",
                        names[2]
                    );
                    let svg = plain_view(width, height, azimuth, elevation, names);
                    let reference = plain_view(width, height, azimuth, elevation, ["x", "y", "z"]);
                    if box_width(&svg) > box_width(&reference) + 0.01 + 1e-9 {
                        faults.push(format!("{case}: the box grew"));
                    }
                    for fault in name_faults(&svg, false) {
                        faults.push(format!("{case}: {fault}"));
                    }
                    let keyed = truss_view(width, height, azimuth, elevation, names, None);
                    for fault in name_faults(&keyed, true) {
                        faults.push(format!("{case}, color key: {fault}"));
                    }
                }
            }
        }
    }
    assert!(faults.is_empty(), "{} faults: {faults:#?}", faults.len());
}
