//! The 3D scene counts designs only, draws its glyphs and line patterns as asked, and labels its
//! open box with the zero and end ticks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{BAD_COLOR, BLUE, NEUTRAL_COLOR};
use designopt_plotting::{
    AxesOptions, Camera3d, FigureOptions, Line3d, LineLayer, LinePattern, Point3d, PointRole,
    Scene3d, SceneLegendEntry, SceneMarker, SceneSymbol, TrussData, TrussPlotOptions, scene3d_svg,
    truss_diagnostic_svg,
};
use ndarray::array;

/// Return a point of the given glyph and role.
fn point(position: [f64; 3], color: [u8; 3], marker: SceneMarker, role: PointRole) -> Point3d {
    Point3d {
        position,
        color,
        radius: 3.0,
        opacity: 1.0,
        marker,
        role,
    }
}

/// Return the SVG of `scene` from the default camera.
fn draw(scene: &Scene3d, normalize_axes: bool) -> String {
    let camera = Camera3d {
        normalize_axes,
        ..Camera3d::default()
    };
    scene3d_svg(
        scene,
        &camera,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap()
    .svg
}

/// The footer counts the 150 designs, not the support-vector rings drawn over 84 of them.
#[test]
fn footer_counts_designs_not_marks() {
    let position = |k: usize| {
        let t = k as f64;
        [t.sin(), (1.3 * t).cos(), (0.7 * t).sin()]
    };
    let mut scene = Scene3d::default();
    scene
        .points
        .extend((0..150).map(|k| point(position(k), BLUE, SceneMarker::Disc, PointRole::Design)));
    scene.points.extend((0..84).map(|k| {
        point(
            position(k),
            NEUTRAL_COLOR,
            SceneMarker::Ring,
            PointRole::Mark,
        )
    }));
    scene.legend = vec![
        SceneLegendEntry {
            label: "accepted".into(),
            color: BLUE,
            symbol: SceneSymbol::Point,
            count: true,
        },
        SceneLegendEntry {
            label: "support vector".into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::Point,
            count: true,
        },
    ];
    let svg = draw(&scene, false);
    assert!(svg.contains("designs shown: 150; omitted as nonfinite: 0"));
    assert!(svg.contains(">accepted (150)<"));
    assert!(svg.contains(">support vector (84)<"));

    // Without `count`, the entry shows its label only.
    scene.legend[1].count = false;
    assert!(draw(&scene, false).contains(">support vector<"));
}

/// A ring is an open circle; a cross and a disc stay filled glyphs.
#[test]
fn ring_marker_is_open() {
    let scene = Scene3d {
        points: vec![point(
            [0.0; 3],
            BAD_COLOR,
            SceneMarker::Ring,
            PointRole::Mark,
        )],
        ..Scene3d::default()
    };
    let svg = draw(&scene, false);
    let data = &svg[svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
    assert!(data.contains("<circle") && data.contains("fill=\"none\" stroke=\"#ee6677\""));
}

/// Dashes and dots grow with the line width, so the dots of a wide line stay apart.
#[test]
fn line_patterns_scale_with_width() {
    let line = |pattern: LinePattern, width: f64| Line3d {
        points: [[0.0; 3], [1.0, 1.0, 1.0]],
        color: BLUE,
        width,
        pattern,
        opacity: 1.0,
        layer: LineLayer::Data,
    };
    let scene = Scene3d {
        lines: vec![
            line(LinePattern::Dotted, 3.0),
            line(LinePattern::Dashed, 2.0),
        ],
        ..Scene3d::default()
    };
    let svg = draw(&scene, false);
    assert!(svg.contains("stroke-dasharray=\"3.00 6.00\""));
    assert!(svg.contains("stroke-dasharray=\"6.00 4.00\""));
}

/// The box labels zero and both end ticks of every axis, also in a small view where the end
/// ticks of two axes meet at a shared box corner.
#[test]
fn box_ticks_keep_zero_and_ends() {
    let scene = Scene3d {
        points: vec![point([0.0; 3], BLUE, SceneMarker::Disc, PointRole::Design)],
        axis_limits: Some([[-6.0, 6.0]; 3]),
        ..Scene3d::default()
    };
    for size in [480, 320] {
        let svg = scene3d_svg(
            &scene,
            &Camera3d::default(),
            &FigureOptions {
                width: size,
                height: size,
                ..FigureOptions::default()
            },
            &AxesOptions::default(),
        )
        .unwrap()
        .svg;
        for text in [">\u{2212}5<", ">0<", ">5<"] {
            assert_eq!(svg.matches(text).count(), 3, "{size} pixels: {text}");
        }
    }
}

/// The note says only that the axes are normalized, and only when they are.
#[test]
fn note_names_only_the_axis_normalization() {
    let scene = Scene3d {
        points: vec![point(
            [0.0, 1.0, 2.0],
            BLUE,
            SceneMarker::Disc,
            PointRole::Design,
        )],
        ..Scene3d::default()
    };
    assert!(draw(&scene, true).contains("each axis normalized separately"));
    let plain = draw(&scene, false);
    assert!(!plain.contains("normalized") && !plain.contains("azimuth"));
}

/// The 3D truss diagnostic dashes compression members and draws tension members solid.
#[test]
fn compression_members_dashed_in_3d() {
    let nodes = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let plot = truss_diagnostic_svg(
        &TrussData {
            node_positions: nodes.view(),
            connectivity: &[[0, 1], [1, 2]],
            cross_section_areas: None,
            element_response: Some(&[-1.0, 1.0]),
            node_displacements: None,
        },
        &TrussPlotOptions {
            camera: Some(Camera3d::default()),
            ..TrussPlotOptions::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    let data = &plot.svg[plot.svg.find("<g clip-path=\"url(#data)\">").unwrap()..];
    let members: Vec<&str> = data
        .split("<path ")
        .skip(1)
        .filter(|tag| tag.contains("stroke-linecap"))
        .collect();
    let dashed = members
        .iter()
        .filter(|tag| tag.contains("stroke-dasharray"))
        .count();
    assert!(dashed > 0 && dashed < members.len(), "{members:?}");
}
