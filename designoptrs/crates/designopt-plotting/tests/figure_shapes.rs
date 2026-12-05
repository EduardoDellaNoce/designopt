//! Protects the figure shape sizes: the golden-ratio landscape and portrait sizes, the square size,
//! the shape names, the default plot size, and the requested size of an equal-scale view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{FigureColumn, FigureShape, GOLDEN_RATIO, figure_size, item_color};
use designopt_plotting::{AxesOptions, Camera3d, FigureOptions, Point3d, Scene3d, scene3d_svg};

/// Return the number written after ` name="` in `tag`.
fn attribute(tag: &str, name: &str) -> f64 {
    let start = tag
        .find(&format!(" {name}=\""))
        .unwrap_or_else(|| panic!("no {name} attribute"))
        + name.len()
        + 3;
    let length = tag[start..].find('"').expect("closing quote");
    tag[start..start + length].parse().expect("number")
}

/// Return the saved size `[width, height]` and the data clip rectangle `[x, y, width, height]`.
fn saved_size_and_data_area(svg: &str) -> ([f64; 2], [f64; 4]) {
    let root = &svg[..svg.find('>').expect("root tag")];
    let (_, clip) = svg
        .split_once("<clipPath id=\"data\"><rect")
        .expect("data clip path");
    let clip = &clip[..clip.find("/>").expect("end of the clip rectangle")];
    (
        [attribute(root, "width"), attribute(root, "height")],
        ["x", "y", "width", "height"].map(|name| attribute(clip, name)),
    )
}

/// Return a side view (azimuth 30, elevation 0) of the corners of [0, 10] x [0, 10] x [0, `depth`].
fn side_view(depth: f64, width: u32, height: u32) -> String {
    let points = (0..8)
        .map(|corner| Point3d {
            position: [
                if corner & 1 == 1 { 10.0 } else { 0.0 },
                if corner & 2 == 2 { 10.0 } else { 0.0 },
                if corner & 4 == 4 { depth } else { 0.0 },
            ],
            color: item_color(corner),
            radius: 4.0,
        })
        .collect();
    let scene = Scene3d {
        points,
        ..Scene3d::default()
    };
    let camera = Camera3d {
        azimuth: 30.0,
        elevation: 0.0,
        normalize_axes: false,
        axis_labels: ["x", "y", "z"].map(String::from),
    };
    let options = FigureOptions {
        width,
        height,
        ..FigureOptions::default()
    };
    scene3d_svg(&scene, &camera, &options, &AxesOptions::default())
        .unwrap()
        .svg
}

/// An equal-scale view with wide content keeps its requested size and centers its data area.
#[test]
fn equal_scale_view_with_wide_content_keeps_its_requested_size() {
    // The flat box is about 2.7 times wider than high. The cube fills the room between the bands.
    let (flat_size, flat_area) = saved_size_and_data_area(&side_view(5.0, 480, 480));
    let (cube_size, cube_area) = saved_size_and_data_area(&side_view(10.0, 480, 480));
    assert_eq!(flat_size, [480.0, 480.0]);
    assert_eq!(cube_size, [480.0, 480.0]);
    assert!(
        flat_area[3] < cube_area[3] - 100.0,
        "the flat box is not wide content: data areas {flat_area:?} and {cube_area:?}"
    );
    let center = |area: [f64; 4]| area[1] + area[3] / 2.0;
    assert!(
        (center(flat_area) - center(cube_area)).abs() <= 0.01,
        "the data area {flat_area:?} is not centered on {cube_area:?}"
    );
}

/// Every figure shape and width class gives its documented size and ratio.
#[test]
fn figure_sizes_follow_the_shape_rules() {
    let expected = [
        (FigureShape::Landscape, FigureColumn::Full, [640, 396]),
        (FigureShape::Landscape, FigureColumn::Single, [453, 280]),
        (FigureShape::Square, FigureColumn::Full, [480, 480]),
        (FigureShape::Square, FigureColumn::Single, [453, 453]),
        (FigureShape::Portrait, FigureColumn::Full, [525, 850]),
        (FigureShape::Portrait, FigureColumn::Single, [453, 733]),
    ];
    for (shape, column, size) in expected {
        assert_eq!(figure_size(shape, column), size, "{shape:?} {column:?}");
        let [width, height] = size.map(f64::from);
        let (ratio, short) = match shape {
            FigureShape::Landscape => (width / height, height),
            FigureShape::Portrait => (height / width, width),
            FigureShape::Square => (1.0, 1.0),
        };
        let tolerance = if shape == FigureShape::Square {
            0.0
        } else {
            // Whole-pixel sides move the ratio by up to half a pixel over the short side.
            0.5 / short * GOLDEN_RATIO.max(1.0)
        };
        let target = if shape == FigureShape::Square {
            1.0
        } else {
            GOLDEN_RATIO
        };
        assert!(
            (ratio - target).abs() <= tolerance,
            "{shape:?} {column:?}: {ratio}"
        );
    }
}

/// Shape names round-trip, and the default and `with_shape` sizes follow the shapes.
#[test]
fn shape_names_and_the_default_size_agree() {
    for shape in [
        FigureShape::Landscape,
        FigureShape::Square,
        FigureShape::Portrait,
    ] {
        assert_eq!(FigureShape::from_name(shape.as_str()), Some(shape));
    }
    assert_eq!(FigureShape::from_name("golden"), None);
    // The choice-name rule folds ASCII case, as for the column names.
    assert_eq!(FigureShape::from_name("Square"), Some(FigureShape::Square));
    let default = FigureOptions::default();
    assert_eq!(
        [default.width, default.height],
        figure_size(FigureShape::Landscape, FigureColumn::Full)
    );
    let square = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    assert_eq!([square.width, square.height], [480, 480]);
    square.validate().unwrap();
}
