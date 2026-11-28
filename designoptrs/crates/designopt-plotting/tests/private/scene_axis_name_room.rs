//! Private tests of the room beside the box of a 3D scene view: long axis names beside the box
//! stay inside the figure, and left of the data area on the side of a color key, measured with
//! the text width estimate of the crate, also when they need two lines and a smaller box; making
//! that room never enlarges the box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Camera3d, Point3d, Scene3d, SceneLegendEntry, SceneRenderExtras, SceneSymbol, render_scene,
    scene3d_svg,
};
use crate::frame::{ColorMap, Colorbar, text_width};
use crate::style::{FigureColumn, FigureShape, GRID_DARK, item_color};
use crate::{Axis, PlotOptions, TrussData, TrussPlotOptions, truss_diagnostic_svg};
use ndarray::Array2;

/// The axis names of the propeller views of the UAV example.
const LONG_NAMES: [&str; 3] = ["Diameter [inch]", "Pitch [inch]", "Mass of four [g]"];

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

/// Return the truss diagnostic of the eight nodes of [`corners`] and the members 0-7 and 1-6
/// with the responses -1 and 2 (a diverging color key), seen by [`camera`] with [`LONG_NAMES`].
/// `key_title` is the title of the color key (`None`: the default "member response", which takes
/// two lines of the key).
fn truss_view(
    width: u32,
    height: u32,
    azimuth: f64,
    elevation: f64,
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
        camera: Some(camera(azimuth, elevation, LONG_NAMES)),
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

/// Return the left and right ends, on the screen, of the text element `tag` (its start tag) that
/// writes `text`: from its `x`, `font-size`, and `text-anchor` and the crate's text width
/// estimate, or, for a name turned by `rotate(-90 ...)` about its baseline at `x`, from the
/// label size: three quarters of it left of the baseline (the letters) and one quarter right of
/// it (the descenders).
fn tag_span(tag: &str, text: &str) -> (f64, f64) {
    let attribute = |name: &str| {
        let (_, rest) = tag.split_once(&format!(" {name}=\""))?;
        rest.split_once('"').map(|(value, _)| value)
    };
    let x: f64 = attribute("x").expect("x").parse().expect("number");
    let size: f64 = attribute("font-size")
        .expect("font-size")
        .parse()
        .expect("number");
    if attribute("transform").is_some_and(|value| value.starts_with("rotate(-90 ")) {
        return (x - 0.75 * size, x + 0.25 * size);
    }
    let width = text_width(text, size);
    match attribute("text-anchor").unwrap_or("start") {
        "end" => (x - width, x),
        "middle" => (x - width / 2.0, x + width / 2.0),
        _ => (x, x + width),
    }
}

/// Return the left and right ends of each drawn line of the axis name `name` (see [`tag_span`]).
/// A name on one line, horizontal or turned, is one text element; a name on two lines is two
/// consecutive text elements, split at its last space. `None`: the view draws no such name (an
/// axis whose box edge is shorter than 40 pixels gets no name).
fn name_spans(svg: &str, name: &str) -> Option<Vec<(f64, f64)>> {
    let element = |text: &str| {
        let end = svg.find(&format!(">{text}</text>"))?;
        let start = svg[..end].rfind("<text ").expect("text element start");
        Some((start, end))
    };
    if let Some((start, end)) = element(name) {
        return Some(vec![tag_span(&svg[start..end], name)]);
    }
    let (first, last) = name.rsplit_once(' ')?;
    let (start, end) = element(first)?;
    let after = &svg[end + first.len() + 8..];
    let (tag, rest) = after.split_once('>')?;
    (tag.starts_with("<text ") && rest.starts_with(&format!("{last}</text>")))
        .then(|| vec![tag_span(&svg[start..end], first), tag_span(tag, last)])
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

/// Return the names of [`LONG_NAMES`] whose drawn lines leave `[0, right_limit]`, with their
/// spans, for an assertion message.
fn names_outside(svg: &str, right_limit: f64) -> Vec<String> {
    LONG_NAMES
        .iter()
        .filter_map(|name| {
            let spans = name_spans(svg, name)?;
            spans
                .iter()
                .any(|&(left, right)| left < 0.0 || right > right_limit + 1e-6)
                .then(|| format!("{name:?} at {spans:.2?}"))
        })
        .collect()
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
        assert!(name_spans(&svg, name).is_some(), "{name:?} is not drawn");
    }
    let outside = names_outside(&svg, 480.0);
    assert!(outside.is_empty(), "names outside [0, 480]: {outside:?}");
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
            for (left, right) in name_spans(&reference, name).unwrap_or_default() {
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
        let outside = names_outside(&svg, right_limit);
        assert!(
            outside.is_empty(),
            "case {case}: names outside [0, {right_limit:.2}]: {outside:?}"
        );
        assert!(
            box_width(&svg) <= box_width(&reference) + 0.01 + 1e-9,
            "case {case}: the box grew from {:.2} to {:.2} pixels",
            box_width(&reference),
            box_width(&svg)
        );
    }
}

/// Truss diagnostic side views whose names do not fit beside an 80-pixel box write their names
/// in a compact form (two lines, and a turned name for the vertical axis when two lines are not
/// enough), so every drawn name lies inside the figure and left of the color key.
///
/// Fixture: [`truss_view`] with the one-line key title "response" at elevation 0 degrees: (1)
/// 480 x 480 at azimuth 315 degrees; (2) 480 x 480 at azimuth 45 degrees; (3) 420 x 460 at
/// azimuth 45 degrees. Expected: each drawn line of each name of [`LONG_NAMES`] spans a part of
/// [0, data-area right edge], and "Mass of four [g]" is drawn in every case.
///
/// Regression: the box kept at least 80 pixels of width and the names one line, so
/// "Mass of four [g]" spanned [-13.09, 101.47] in case 1 and began at -43.09 in case 3, and
/// "Diameter [inch]" spanned [288.04, 400.68] in case 2, past the data-area edge at 322.86, over
/// the color key.
#[test]
fn truss_side_views_fit_their_names_in_a_compact_form() {
    for (width, height, azimuth) in [(480, 480, 315.0), (480, 480, 45.0), (420, 460, 45.0)] {
        let svg = truss_view(width, height, azimuth, 0.0, Some("response"));
        assert!(
            name_spans(&svg, LONG_NAMES[2]).is_some(),
            "{width} x {height}, azimuth {azimuth}: the vertical axis has no name"
        );
        let right_limit = data_area(&svg, "x") + data_area(&svg, "width");
        let outside = names_outside(&svg, right_limit);
        assert!(
            outside.is_empty(),
            "{width} x {height}, azimuth {azimuth}: names outside [0, {right_limit:.2}]: \
             {outside:?}"
        );
    }
}

/// At every figure size that the project uses for 3D views, at any of the sampled camera
/// angles, with and without a color key, every drawn axis name lies inside the figure and left
/// of the color key, and the box is never wider than with one-letter names.
///
/// Fixture: the sizes 480 x 480 (square), 420 x 460 and 420 x 360 (UAV grid panels), and
/// 640 x 396 (landscape); azimuths 0 to 315 degrees in 45-degree steps; elevations 0, 25, 45, 70,
/// and 90 degrees (45 and 90 hold the views whose edges tie on the screen). Without a key: [`corner_scene`] drawn by `render_scene`, with [`LONG_NAMES`] and with
/// the one-letter names "x", "y", "z" for reference. With a key: [`truss_view`] with the default
/// two-line key title. Expected: each drawn line of each long name spans a part of [0, width], or
/// of [0, data-area right edge] with the key; without a key, the box is at most 0.01 pixel wider
/// than the reference box (see `room_for_long_axis_names_never_enlarges_the_box`).
///
/// Regression: names that passed the figure edge or crossed the color key at sizes that the
/// project draws, because the box did not shrink below 80 pixels and names kept one line; and an
/// edge choice that depended on rounding, so the measured layout and the drawn layout of a view
/// at azimuth 90 degrees or at a 45-degree plan view differed and the drawn name passed the edge.
#[test]
fn axis_names_fit_at_the_project_figure_sizes() {
    let sizes = [(480, 480), (420, 460), (420, 360), (640, 396)];
    for (width, height) in sizes {
        let options = PlotOptions {
            width,
            height,
            ..PlotOptions::default()
        };
        for elevation in [0.0, 25.0, 45.0, 70.0, 90.0] {
            for step in 0..8 {
                let azimuth = 45.0 * f64::from(step);
                let case = format!("{width} x {height}, azimuth {azimuth}, elevation {elevation}");
                let draw = |names: [&str; 3]| {
                    render_scene(
                        &corner_scene(),
                        &camera(azimuth, elevation, names),
                        &options,
                        SceneRenderExtras::default(),
                    )
                    .unwrap()
                    .svg
                };
                let svg = draw(LONG_NAMES);
                let outside = names_outside(&svg, f64::from(width));
                assert!(outside.is_empty(), "{case}: names outside: {outside:?}");
                let reference = draw(["x", "y", "z"]);
                assert!(
                    box_width(&svg) <= box_width(&reference) + 0.01 + 1e-9,
                    "{case}: the box grew"
                );
                let keyed = truss_view(width, height, azimuth, elevation, None);
                let right_limit = data_area(&keyed, "x") + data_area(&keyed, "width");
                let outside = names_outside(&keyed, right_limit);
                assert!(
                    outside.is_empty(),
                    "{case}, color key: names outside [0, {right_limit:.2}]: {outside:?}"
                );
            }
        }
    }
}
