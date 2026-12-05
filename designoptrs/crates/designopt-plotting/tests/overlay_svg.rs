//! Geometry overlays draw their layers with truthful counts and legend entries, and a titled grid adds one title.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::MarkerShape;
use designopt_plotting::style::{BLUE, NEUTRAL_COLOR, PURPLE, YELLOW};
use designopt_plotting::{
    AxesOptions, AxisScale, FigureOptions, LinePattern, OverlayGeometry, OverlayLayer,
    OverlayOptions, overlay_svg, svg_grid, svg_grid_with_title,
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

/// Return the four overlay layers: square, dashed polyline, cross markers, and a label-only layer.
fn layers() -> Vec<OverlayLayer> {
    vec![
        OverlayLayer {
            label: "square".into(),
            color: BLUE,
            geometry: OverlayGeometry::Polygon {
                vertices: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                fill_opacity: 0.15,
                outline: Some(LinePattern::Solid),
                line_width: 1.7,
            },
        },
        OverlayLayer {
            label: "path".into(),
            color: PURPLE,
            geometry: OverlayGeometry::Polyline {
                points: vec![
                    [0.0, 2.0],
                    [1.0, 2.5],
                    [f64::NAN, 3.0],
                    [2.0, 3.0],
                    [3.0, 2.0],
                ],
                pattern: LinePattern::Dashed,
                line_width: 2.5,
            },
        },
        OverlayLayer {
            label: "crosses".into(),
            color: YELLOW,
            geometry: OverlayGeometry::Markers {
                points: vec![[0.5, 0.5], [f64::INFINITY, 1.0], [2.0, 1.5]],
                shape: MarkerShape::Cross,
                size: 10.0,
            },
        },
        OverlayLayer {
            label: "kind of space".into(),
            color: NEUTRAL_COLOR,
            geometry: OverlayGeometry::Polygon {
                vertices: Vec::new(),
                fill_opacity: 0.3,
                outline: Some(LinePattern::Dotted),
                line_width: 1.1,
            },
        },
    ]
}

/// An overlay draws its geometry, counts omissions, and keeps legend-only entries.
#[test]
fn overlay_draws_polygons_lines_and_markers_and_counts_omissions() {
    let options = FigureOptions::default();
    let options_axes = AxesOptions {
        x_label: "Mass [g]".into(),
        y_label: "Size [inch]".into(),
        ..AxesOptions::default()
    };
    let plot = overlay_svg(
        &layers(),
        &OverlayOptions::default(),
        &options,
        &options_axes,
    )
    .unwrap();
    parse(&plot.svg);
    // 4 square vertices, 4 finite polyline points, and 2 finite markers; one NaN point and one
    // infinite marker are skipped.
    assert_eq!((plot.plotted, plot.skipped), (10, 2));
    assert!(
        plot.svg
            .contains("points shown: 10; omitted as nonfinite: 2")
    );
    for label in ["square", "path", "crosses", "kind of space"] {
        assert_eq!(
            plot.svg.matches(&format!(">{label}</text>")).count(),
            1,
            "{label}"
        );
    }
    assert!(plot.svg.contains("fill=\"#4477aa\" fill-opacity=\"0.15\""));
    // The dash pattern 3.7 and 1.6 scales with the 2.5-pixel line width.
    assert!(plot.svg.contains("stroke-dasharray=\"9.25 4.00\""));

    let mut broken = layers();
    broken[0].geometry = OverlayGeometry::Polygon {
        vertices: vec![[0.0, 0.0], [f64::NAN, 0.0], [1.0, 1.0]],
        fill_opacity: 0.1,
        outline: None,
        line_width: 1.4,
    };
    let plot = overlay_svg(&broken, &OverlayOptions::default(), &options, &options_axes).unwrap();
    // A polygon with a nonfinite vertex is omitted whole, so its 3 vertices count as skipped.
    assert_eq!((plot.plotted, plot.skipped), (6, 5));

    let logarithmic = options.clone();
    let logarithmic_axes = AxesOptions {
        x_scale: AxisScale::Log,
        ..options_axes.clone()
    };
    assert!(
        overlay_svg(
            &layers(),
            &OverlayOptions::default(),
            &logarithmic,
            &logarithmic_axes
        )
        .is_err()
    );
    let mut opaque = layers();
    opaque[0].geometry = OverlayGeometry::Polygon {
        vertices: vec![[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        fill_opacity: 1.5,
        outline: None,
        line_width: 1.4,
    };
    assert!(overlay_svg(&opaque, &OverlayOptions::default(), &options, &options_axes).is_err());
}

/// A titled grid draws its title once above the composed panels and keeps every panel.
#[test]
fn svg_grid_with_title_adds_one_title() {
    let options = FigureOptions {
        width: 420,
        height: 360,
        ..FigureOptions::default()
    };
    let options_axes = AxesOptions::default();
    let panel = overlay_svg(
        &layers(),
        &OverlayOptions::default(),
        &options,
        &options_axes,
    )
    .unwrap();
    let panels = [panel.clone(), panel];
    let title = "Component 1: motor solution spaces";
    let titled = svg_grid_with_title(&panels, 2, title, 18.0).unwrap();
    parse(&titled.svg);
    assert_eq!(
        titled
            .svg
            .matches(">Component 1: motor solution spaces</text>")
            .count(),
        1
    );
    assert_eq!(titled.svg.matches("<svg ").count(), 3);
    assert_eq!(
        (titled.plotted, titled.skipped),
        (2 * panels[0].plotted, 2 * panels[0].skipped)
    );
    let plain = svg_grid(&panels, 2).unwrap();
    let height = |svg: &str| -> u32 {
        svg.split_once(" height=\"")
            .and_then(|(_, tail)| tail.split_once('"'))
            .and_then(|(value, _)| value.parse().ok())
            .unwrap()
    };
    assert_eq!(height(&titled.svg), height(&plain.svg) + 34);
    let large = svg_grid_with_title(&panels, 2, title, 36.0).unwrap();
    assert!(large.svg.contains("y=\"44.0\" text-anchor=\"middle\""));
    assert!(large.svg.contains("font-size=\"36\" fill=\""));
    assert_eq!(large.svg.matches(&format!(">{title}</text>")).count(), 1);
    assert_eq!(height(&large.svg), height(&plain.svg) + 52);
    assert_eq!(
        svg_grid_with_title(&panels, 2, "", 18.0).unwrap().svg,
        plain.svg
    );
    for size in [0.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            svg_grid_with_title(&panels, 2, title, size),
            Err(designopt_plotting::DesignOptError::InvalidInput(_))
        ));
    }
}
