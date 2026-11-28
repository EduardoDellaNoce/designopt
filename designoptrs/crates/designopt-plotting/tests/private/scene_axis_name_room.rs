//! Private tests of the room for the box text of a 3D scene view: the axis names stay inside the
//! figure in both directions, keep off the color key, and cross no tick label and no other axis
//! name, measured with the text boxes of the crate (its text width estimate and the em box of
//! each line), also when they take two lines and a smaller box; making that room never enlarges
//! the box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Camera3d, Point3d, Scene3d, SceneLegendEntry, SceneRenderExtras, SceneSymbol, boxes_cross,
    render_scene, scene3d_svg, text_box,
};
use crate::frame::{ColorMap, Colorbar, text_width};
use crate::style::{FigureColumn, FigureShape, GRID_DARK, item_color};
use crate::{Axis, PlotOptions, TrussData, TrussPlotOptions, truss_diagnostic_svg};
use ndarray::Array2;

/// The axis names of the propeller views of the UAV example.
const LONG_NAMES: [&str; 3] = ["Diameter [inch]", "Pitch [inch]", "Mass of four [g]"];

/// [`LONG_NAMES`] with a longer name of the vertical axis, 215 pixels on one line.
const LONGER_NAMES: [&str; 3] = [
    "Diameter [inch]",
    "Pitch [inch]",
    "Mass of all four propellers [g]",
];

/// The figure sizes that the project draws 3D views at: the square figure, the two UAV grid
/// panels, and the landscape figure.
const PROJECT_SIZES: [(u32, u32); 4] = [(480, 480), (420, 460), (420, 360), (640, 396)];

/// Return the eight corners of the box [5, 15] x [2, 12] x [30, 260], corner `c` taking the high
/// end of axis `i` when bit `i` of `c` is set.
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

/// Return the SVG of [`corner_scene`] drawn by `render_scene` at `width` x `height` pixels, seen
/// by [`camera`] with `names`, without a color key.
fn plain_view(width: u32, height: u32, azimuth: f64, elevation: f64, names: [&str; 3]) -> String {
    let options = PlotOptions {
        width,
        height,
        ..PlotOptions::default()
    };
    render_scene(
        &corner_scene(),
        &camera(azimuth, elevation, names),
        &options,
        SceneRenderExtras::default(),
    )
    .unwrap()
    .svg
}

/// Return the truss diagnostic of the eight nodes of [`corners`] and the members 0-7 and 1-6
/// with the responses -1 and 2 (a diverging color key), seen by [`camera`] with `names`.
/// `key_title` is the title of the color key (`None`: the default "member response", which takes
/// two lines of the key).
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
    let options = PlotOptions {
        width,
        height,
        ..PlotOptions::default()
    };
    truss_diagnostic_svg(&data, &style, &options).unwrap().svg
}

/// Return the number written after ` name="` in `tag`.
fn number(tag: &str, name: &str) -> Option<f64> {
    let (_, rest) = tag.split_once(&format!(" {name}=\""))?;
    rest.split_once('"')?.0.parse().ok()
}

/// The box text of a drawn scene view, as the checks of these tests see it.
struct BoxTextBoxes {
    /// Screen boxes of the lines of the axis names (the texts with a `font-size`), and their
    /// text.
    names: Vec<([f64; 4], String)>,
    /// Screen boxes of the tick labels (the texts without a `font-size`, at the root size).
    ticks: Vec<[f64; 4]>,
}

/// Return the boxes of the box text of `svg`: the texts between the grey path of the box edges
/// and the clipped data group. Each box is the crate's `text_box` of the text, from its `x`, `y`,
/// `font-size` (the root size, 14 pixels, without one), `text-anchor`, and the crate's text width
/// estimate, turned with the text when it carries `rotate(-90 ...)`.
fn box_text_boxes(svg: &str) -> BoxTextBoxes {
    let edges = format!("\" stroke=\"{GRID_DARK}\" stroke-width=\"0.8\" fill=\"none\"/>");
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

/// Return every way in which the axis names of the view `svg` break the rules of these tests,
/// as text for an assertion message; empty when they keep them. The rules: each line of each
/// axis name lies inside the figure, `[0, width] x [0, height]` of the root `<svg>`, and, when
/// `key` is true, ends at or left of the right edge of the data area (the color key is to its
/// right); no line of an axis name crosses a tick label or a line of another axis name (two
/// boxes cross when they overlap with a positive area, 1e-6 pixel of tolerance). The lines of
/// one name never cross each other: their baselines are 1.2 label sizes apart, more than the
/// one-size height of their boxes, so the test compares all lines with each other.
fn name_faults(svg: &str, key: bool) -> Vec<String> {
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
        if left < -1e-6 || right > right_limit + 1e-6 || top < -1e-6 || bottom > height + 1e-6 {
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

/// Return the SVG of a view like the propeller assignment views of the UAV example: the points of
/// [`corner_scene`], a title, and a legend of seven entries, drawn by `scene3d_svg` at the
/// full-width square size (480 x 480 pixels) and the default text sizes, seen at the default
/// camera angles (azimuth 35 degrees, elevation 25 degrees) by [`camera`] with `names`.
fn assignment_view(names: [&str; 3]) -> String {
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
    let options = PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    scene3d_svg(&scene, &camera(35.0, 25.0, names), &options)
        .unwrap()
        .svg
}

/// Return the `width` and `height` of the root `<svg>` element of `svg`: the saved figure size in
/// pixels.
fn saved_size(svg: &str) -> (f64, f64) {
    let root = &svg[..svg.find('>').expect("root tag")];
    (
        number(root, "width").unwrap(),
        number(root, "height").unwrap(),
    )
}

/// In a square 480 x 480 view at the default text sizes, the axis name "Mass of four [g]" beside
/// the box lies inside the figure, and so do the two other axis names, without crossing tick
/// labels or each other.
///
/// Fixture: [`assignment_view`] with the axis names of [`LONG_NAMES`]. Each axis is normalized
/// separately. The vertical axis runs up the screen, so its name sits left of the leftmost box
/// edge. Expected: all three names are drawn, and [`name_faults`] finds nothing.
///
/// Regression: the room beside the box came from the text heights (58 pixels at the default
/// sizes), so the 115-pixel name "Mass of four [g]" began about 35 pixels left of the figure edge
/// and was cut off.
#[test]
fn long_axis_name_beside_the_box_stays_inside_a_square_view() {
    let svg = assignment_view(LONG_NAMES);
    for name in LONG_NAMES {
        assert!(draws_name(&svg, name), "{name:?} is not drawn");
    }
    let faults = name_faults(&svg, false);
    assert!(faults.is_empty(), "{faults:#?}");
}

/// A square view that is laid out again for its long axis names is saved at exactly its requested
/// 480 x 480 pixels, the size of the same view with short names, and its names keep the rules of
/// [`name_faults`].
///
/// Fixture: [`assignment_view`] with [`LONG_NAMES`] and, for reference, with the one-letter names
/// "x", "y", and "z", which fit, so the reference keeps the first layout. Expected: the box of
/// the long-name view is more than one pixel narrower than the reference box (the view is laid
/// out again); both views are 480 x 480 pixels; [`name_faults`] finds nothing.
///
/// Regression: the canvas trimmed the empty bands above and below the smaller box of the new
/// layout, so the view was saved at 480 x 470 pixels and lost its square shape.
#[test]
fn square_view_laid_out_again_keeps_its_requested_size() {
    let reference = assignment_view(["x", "y", "z"]);
    let svg = assignment_view(LONG_NAMES);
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

/// When a view makes room for long axis names, the names keep the rules of [`name_faults`], and
/// the box is never wider than in the first layout.
///
/// Fixture: the points of [`corner_scene`] with each axis normalized separately, the default text
/// sizes, no title, and no legend, in three cases: (A) a 320 x 480 view at azimuth 35 degrees and
/// elevation 25 degrees; (B) a 320 x 480 view at azimuth 300 degrees and elevation 70 degrees;
/// (C) a 480 x 480 view at azimuth 35 degrees and elevation 25 degrees with a diverging color key
/// for responses in [-1, 2], as a truss diagnostic draws it. Each case draws the names of
/// [`LONG_NAMES`] and, for reference, the one-letter names "x", "y", and "z". The first layout does
/// not read the names, and the one-letter names fit, so the reference view keeps the first layout.
/// Expected: no fault in either view; the box of the long-name view is at most as wide as the box
/// of the reference view, within 0.01 pixel (the path of the box edges writes its coordinates with
/// two decimals, so a moved box of one scale can measure 0.01 pixel wider).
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

/// Crowded truss diagnostics, where the names do not fit beside an 80-pixel box on one line,
/// keep the rules of [`name_faults`] and draw the name of the vertical axis.
///
/// Fixture: [`truss_view`] with the one-line key title "response": (1) 480 x 480, azimuth 315
/// degrees, elevation 0; (2) 480 x 480, azimuth 45, elevation 0; (3) 420 x 460, azimuth 45,
/// elevation 0, all with [`LONG_NAMES`]; (4) 420 x 460, azimuth 55, elevation 45, with
/// [`LONG_NAMES`]; (5) 480 x 480, azimuth 270, elevation 70, with [`LONGER_NAMES`]. Expected: no
/// fault, and the name of the vertical axis is drawn.
///
/// Regression: cases 1 to 3: the box kept at least 80 pixels of width and the names one line, so
/// "Mass of four [g]" spanned [-13.09, 101.47] in case 1 and began at -43.09 in case 3, and
/// "Diameter [inch]" spanned [288.04, 400.68] in case 2, past the data-area edge at 322.86. Cases
/// 4 and 5: names turned to read upward along their edge were checked only for their width, so
/// the turned "Pitch [inch]" crossed the tick label "100" of the vertical axis in case 4, and the
/// turned "Mass of all four propellers [g]" spanned y in [-27.20, 188.00] in a 366-pixel-high
/// figure in case 5.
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

/// At every figure size that the project uses for 3D views, at the sampled camera angles, with
/// and without a color key, the axis names keep the rules of [`name_faults`]: inside the figure
/// in both directions, off the color key, and crossing no tick label and no other name; and the
/// box is never wider than with one-letter names.
///
/// Fixture: [`PROJECT_SIZES`]; azimuths 0 to 330 degrees in 30-degree steps; elevations 0, 25,
/// 45, 70, and 90 degrees; the names of [`LONG_NAMES`] and of [`LONGER_NAMES`]. Without a key:
/// [`plain_view`], and for reference the same view with the one-letter names "x", "y", "z".
/// With a key: [`truss_view`] with the default two-line key title. Expected: no fault; the box
/// of each plain view is at most 0.01 pixel wider than its reference box (see
/// `room_for_long_axis_names_never_enlarges_the_box`).
///
/// Regression: names that passed the figure edge, crossed the color key, crossed tick labels or
/// each other at sizes that the project draws: a box that did not shrink below 80 pixels and
/// one-line names; turned names checked only for their width; names of the floor axes of a side
/// view (elevation 0) that sat on each other, because a tied choice of edges put both on one
/// side; and an edge choice that depended on rounding, so the measured and the drawn layout of a
/// view such as azimuth 90 degrees differed.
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
