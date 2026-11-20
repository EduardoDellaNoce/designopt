//! Convex hull figures draw the supplied facets: one segment per edge, or one translucent triangle per facet.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{PlotOptions, convex_hull_scene, convex_hull_svg};
use ndarray::array;

/// Parse an SVG document completely and fail on malformed XML.
fn parse(svg: &str) {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
}

/// A two-coordinate hull draws one separate segment per edge, and a one-coordinate hull its two endpoints.
///
/// The unit square has four edges, given out of boundary order, so joined edges would draw diagonal chords.
/// The figure counts four facets, draws four separate segments (`M` commands of the hull path), and parses.
/// The one-coordinate hull has two endpoint facets.
/// Regression: a figure that recomputes, drops, joins, or misindexes facets.
#[test]
fn convex_hull_svg_draws_one_segment_per_edge() {
    let square = array![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let edges = array![[0_usize, 1], [2, 3], [1, 2], [3, 0]];
    let plot = convex_hull_svg(square.view(), edges.view(), &PlotOptions::default()).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (4, 0));
    parse(&plot.svg);
    assert!(
        plot.svg
            .contains("facets shown: 4; omitted as nonfinite: 0")
    );
    let hull_path = plot
        .svg
        .split("<path d=\"")
        .skip(1)
        .find(|path| path.contains("stroke=\"#4477aa\""))
        .unwrap();
    let data = hull_path.split('"').next().unwrap();
    assert_eq!(data.matches('M').count(), 4);
    assert_eq!(data.matches('L').count(), 4);

    let line = array![[3.0], [1.0], [2.0]];
    let endpoints = array![[1_usize], [0]];
    let plot = convex_hull_svg(line.view(), endpoints.view(), &PlotOptions::default()).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (2, 0));
    parse(&plot.svg);
}

/// A three-coordinate hull scene holds one translucent triangle per supplied facet.
///
/// The four facets of a tetrahedron give four triangles at the face opacity 0.15, with their vertices.
/// Regression: a scene that drops or misindexes facets, or hides points inside the hull.
#[test]
fn convex_hull_scene_has_one_translucent_triangle_per_facet() {
    let tetrahedron = array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ];
    let facets = array![[0_usize, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let scene = convex_hull_scene(tetrahedron.view(), facets.view()).unwrap();
    assert_eq!(scene.triangles.len(), 4);
    assert!(
        scene
            .triangles
            .iter()
            .all(|triangle| triangle.opacity == 0.15)
    );
    assert!(scene.lines.is_empty());
    assert_eq!(
        scene.triangles[3].points,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    );
}

/// Both hull figures reject a facet index outside the point rows instead of drawing another point.
///
/// Regression: a figure that reads past the points or silently skips an invalid facet.
#[test]
fn hull_figures_reject_an_index_outside_the_points() {
    let square = array![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    assert!(
        convex_hull_svg(
            square.view(),
            array![[0_usize, 4]].view(),
            &PlotOptions::default()
        )
        .is_err()
    );
    let tetrahedron = array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ];
    assert!(convex_hull_scene(tetrahedron.view(), array![[0_usize, 1, 4]].view()).is_err());
}
