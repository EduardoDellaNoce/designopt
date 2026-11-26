//! A contour overlay draws its contour layers beneath the labeled series and counts only the series records.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{BLUE, CYAN, FIELD_LINE_COLOR, NEUTRAL_COLOR, darker_color};
use designopt_plotting::{
    ContourData, ContourLayer, ContourSegment, CoordinateOrder, LinePattern, PlotOptions, Series2d,
    SeriesStyle, contour_overlay_svg,
};

/// Parse an SVG document completely and fail on malformed XML.
fn parse(svg: &str) {
    let mut reader = quick_xml::Reader::from_str(svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
}

/// Contour segments are drawn first and are not counted; the series records are.
///
/// Fixture: one dashed layer "level one" of three connected segments at level 1 and one series "path" of four
/// points with lines and markers. Expected: `plotted = 4` and `skipped = 0`, the count note says so, the legend
/// holds both labels once, the layer is one path element whose title is its label, and that path comes before the
/// series path in the SVG, so the series lies on top.
/// Regression: contour segments or their line breaks counted as records, a lost layer legend entry, or series hidden
/// beneath the contours.
#[test]
fn contour_overlay_draws_layers_beneath_series_and_counts_only_series() {
    let segment = |a: [f64; 2], b: [f64; 2]| ContourSegment {
        level: 1.0,
        points: [a, b],
    };
    let contour = ContourData {
        segments: vec![
            segment([0.0, 0.0], [1.0, 0.0]),
            segment([1.0, 0.0], [1.0, 1.0]),
            segment([1.0, 1.0], [2.0, 1.0]),
        ],
        ..ContourData::default()
    };
    let layers = [ContourLayer {
        label: "level one".into(),
        contour: &contour,
        color: NEUTRAL_COLOR,
        pattern: LinePattern::Dashed,
        line_width: 1.5,
    }];
    let series = [Series2d {
        label: "path".into(),
        points: vec![[0.0, 1.0], [0.5, 0.5], [1.5, 0.5], [2.0, 0.0]],
        color: BLUE,
        style: SeriesStyle::LineAndMarkers(CoordinateOrder::AsProvided),
        dashed: false,
    }];
    let plot = contour_overlay_svg(&layers, &series, &PlotOptions::default()).unwrap();
    parse(&plot.svg);
    assert_eq!((plot.plotted, plot.skipped), (4, 0));
    assert!(
        plot.svg
            .contains("data points shown: 4; omitted as nonfinite: 0")
    );
    for label in ["level one", "path"] {
        assert_eq!(
            plot.svg.matches(&format!(">{label}</text>")).count(),
            1,
            "{label}"
        );
    }
    let layer = plot
        .svg
        .find("<title>level one</title>")
        .expect("the layer path carries its label");
    // The data path writes its fill before its stroke; the legend key writes them the other way round.
    let path = plot
        .svg
        .find("fill=\"none\" stroke=\"#4477aa\"")
        .expect("the series path is drawn");
    assert!(layer < path, "the layer must lie beneath the series");
}

/// A contour layer keeps the exact caller color in its lines and its legend key, also a light one.
///
/// Fixture: one solid layer "objective contours" of one segment in the light grey `FIELD_LINE_COLOR` (`#a3aeba`) at
/// 0.5 pixels, and one cyan series "path" of two points. Expected: the layer path and its legend key both have the
/// stroke `#a3aeba`, the darker shade of that grey (80 %, `#828b95`) does not appear, and the series line still has the
/// darker shade of cyan.
/// Regression: layer lines or keys darkened by the light-color rule of the series lines, which drew the objective
/// contours in another grey than the DesignOptPy contour views; or a fix that also stopped darkening the series lines.
#[test]
fn contour_overlay_draws_layers_in_the_exact_caller_color() {
    let contour = ContourData {
        segments: vec![ContourSegment {
            level: 1.0,
            points: [[0.0, 0.0], [1.0, 1.0]],
        }],
        ..ContourData::default()
    };
    let layers = [ContourLayer {
        label: "objective contours".into(),
        contour: &contour,
        color: FIELD_LINE_COLOR,
        pattern: LinePattern::Solid,
        line_width: 0.5,
    }];
    let series = [Series2d {
        label: "path".into(),
        points: vec![[0.0, 1.0], [1.0, 0.0]],
        color: CYAN,
        style: SeriesStyle::Line(CoordinateOrder::AsProvided),
        dashed: false,
    }];
    let plot = contour_overlay_svg(&layers, &series, &PlotOptions::default()).unwrap();
    parse(&plot.svg);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    assert_eq!(
        plot.svg
            .matches(&format!("stroke=\"{}\"", hex(FIELD_LINE_COLOR)))
            .count(),
        2,
        "the layer path and its legend key keep the exact color"
    );
    assert!(!plot.svg.contains(&hex(darker_color(FIELD_LINE_COLOR, 0.8))));
    assert!(plot.svg.contains(&format!(
        "fill=\"none\" stroke=\"{}\"",
        hex(darker_color(CYAN, 0.8))
    )));
}
