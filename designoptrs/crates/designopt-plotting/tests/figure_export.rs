//! Protect the PNG copies of SVG figures, also of figures with far-out coordinates, and the format names of the saved
//! figures.
//! Run with `cargo test -p designopt-plotting --features figure-export`; the manifest builds this file only with the
//! feature (`required-features`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::BLUE;
use designopt_plotting::{
    CoordinateOrder, DesignOptError, FigureExporter, FigureFormat, PlotOptions, Series2d,
    SeriesStyle, diagnostic_svg, svg_grid,
};

/// The exporter writes a PNG file of the figure size times the scale, and the format names follow the build.
///
/// Fixture: a 400 x 300 pixel `diagnostic_svg` plot of one line, written into a temporary folder at scale 1.5.
/// Expected: the file starts with the PNG signature, and its header gives 600 x 450 pixels; a scale of 0 or 9 is an
/// input error and writes no file; `FigureFormat` round-trips its three names, reads `"PNG"` under the choice-name
/// rule, and rejects an unknown name; in this build SVG and PNG are available and PDF is not.
/// Regression: an empty or wrongly sized export, an out-of-range scale that reaches the renderer, or a PDF request
/// that a build without a PDF writer reports as available.
#[test]
fn exporter_writes_a_png_of_the_figure() {
    let plot = diagnostic_svg(
        &[Series2d {
            label: "response".into(),
            points: vec![[0.0, 1.0], [1.0, 3.0], [2.0, 2.0]],
            color: BLUE,
            style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
            dashed: false,
        }],
        &[],
        &[],
        &PlotOptions {
            title: "Export check".into(),
            width: 400,
            height: 300,
            ..PlotOptions::default()
        },
    )
    .unwrap();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("figure.png");
    let exporter = FigureExporter::new();
    exporter.write_png(&plot, &path, 1.5).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']));
    // The IHDR chunk follows the signature: length, type, then width and height as big-endian 32-bit integers.
    assert_eq!(&bytes[12..16], b"IHDR");
    let side = |offset: usize| u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap());
    assert_eq!((side(16), side(20)), (600, 450));
    let rejected = folder.path().join("rejected.png");
    for scale in [0.0, 9.0, f64::NAN] {
        assert!(matches!(
            exporter.write_png(&plot, &rejected, scale),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    assert!(!rejected.exists());
    for format in FigureFormat::ALL {
        assert_eq!(FigureFormat::from_name(format.as_str()), Some(format));
    }
    assert_eq!(FigureFormat::from_name("PNG"), Some(FigureFormat::Png));
    assert_eq!(FigureFormat::from_name("jpeg"), None);
    assert!(FigureFormat::Svg.is_available() && FigureFormat::Png.is_available());
    assert!(!FigureFormat::Pdf.is_available());
}

/// Return a 640 x 579 pixel document with a white background and the given drawing; the size of the figure that
/// first showed the far-coordinate defect.
fn panel_document(drawing: &str) -> designopt_plotting::SvgPlot {
    designopt_plotting::SvgPlot {
        svg: format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"579\" viewBox=\"0 0 640 579\"><rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>{drawing}</svg>"
        ),
        plotted: 1,
        skipped: 0,
        hidden_back_faces: 0,
    }
}

/// The solid line of the figure on which the renderer panicked: 19 points from (105.03, -239170646850.91) down to
/// the data area, drawn with round joins.
const FAR_SOLID_LINE: [[f64; 2]; 19] = [
    [105.03, -239170646850.91],
    [125.05, -9613754.26],
    [145.07, -85482.82],
    [165.09, -7778.05],
    [185.12, -2504.54],
    [205.14, -532.43],
    [225.16, -61.65],
    [245.18, 77.96],
    [265.20, 134.57],
    [285.22, 301.23],
    [305.24, 298.57],
    [325.26, 295.80],
    [345.28, 296.06],
    [365.30, 295.77],
    [385.33, 292.51],
    [405.35, 290.90],
    [425.37, 293.80],
    [445.39, 292.53],
    [465.41, 292.42],
];

/// Return path data of straight segments through `points`, written with full precision.
fn line_data(points: &[[f64; 2]]) -> String {
    let mut data = String::new();
    for (index, point) in points.iter().enumerate() {
        data.push_str(&format!(
            "{}{},{}",
            if index == 0 { 'M' } else { 'L' },
            point[0],
            point[1]
        ));
    }
    data
}

/// A figure with a dashed line through a point far above the canvas writes a PNG copy, and its SVG draws the
/// visible picture as before.
///
/// Fixture: a one-panel `svg_grid` of a 640 x 579 document; a figure grid bounds the coordinates of its panels, as
/// every figure of this crate does. The document holds a dashed line (`stroke-dasharray="5.92 2.56"`, period 8.48,
/// width 1.6) from (100, 300) up to (130, -3.3e11) and down to (400, 200), and, in a clip group of the data area
/// [75, 475.42] x [126, 306], the solid line on which the renderer panicked ([`FAR_SOLID_LINE`]). The reference draws
/// the visible picture without the far points: the dashed line as its first segment up to y = -50 and its second
/// segment from y = -50 on, as a second path whose `stroke-dashoffset` is the stroked length of the original line up
/// to that point, modulo 8.48; and the solid line from its point at y = -50 on. All cuts lie above the canvas.
/// Expected: both PNG copies at scale 1 are written with 640 x 579 pixels; the grid SVG holds no coordinate of
/// magnitude above 1920 (three figure sides); both dashed segments show dark pixels; and at most 8 pixels differ from
/// the reference by more than 2 of 255 in a color channel, none by more than 64. Tolerance: the renderer computes
/// dash positions in 32-bit floats along the stroked length and samples four rows per pixel, so a dash end near a
/// sample row can move by one row, which changes a pixel by at most a quarter of the color range. A straight dashed
/// line with the same stroked length renders the same pixels as the clipped line; a shifted dash pattern or a bent
/// line changes dozens of pixels.
/// Regression: the renderer (`resvg` with `tiny-skia`) panicked on the far solid line, and gave up the dashes of the
/// far dashed line, so a PNG request stopped a whole study; a clipping that moved the dashes after the far point or
/// bent a line.
#[test]
fn dashed_line_through_a_far_point_writes_its_visible_picture() {
    let (start, far, end) = ([100.0_f64, 300.0], [130.0_f64, -3.3e11], [400.0_f64, 200.0]);
    let dashed =
        "fill=\"none\" stroke=\"#444444\" stroke-width=\"1.6\" stroke-dasharray=\"5.92 2.56\"";
    let solid = "fill=\"none\" stroke-linejoin=\"round\" stroke=\"#aa3377\" stroke-width=\"1.6\"";
    let clipped = |drawing: &str| {
        format!(
            "<defs><clipPath id=\"data\"><rect x=\"75\" y=\"126\" width=\"400.42\" height=\"180\"/></clipPath></defs><g clip-path=\"url(#data)\">{drawing}</g>"
        )
    };
    let figure = svg_grid(
        &[panel_document(&format!(
            "<path d=\"{}\" {dashed}/>{}",
            line_data(&[start, far, end]),
            clipped(&format!(
                "<path d=\"{}\" {solid}/>",
                line_data(&FAR_SOLID_LINE)
            ))
        ))],
        1,
    )
    .unwrap();
    // The point of the segment from `a` to `b` at height y, computed from the end near the canvas.
    let at_height =
        |a: [f64; 2], b: [f64; 2], y: f64| [b[0] + (y - b[1]) / (a[1] - b[1]) * (a[0] - b[0]), y];
    let length = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
    let (first_cut, second_cut) = (at_height(far, start, -50.0), at_height(far, end, -50.0));
    let phase = (length(start, far) + length(far, second_cut)).rem_euclid(8.48);
    // The solid line crosses y = -50 between its points 7 and 8 (y = -61.65 and y = 77.96).
    let mut visible_solid = vec![at_height(FAR_SOLID_LINE[6], FAR_SOLID_LINE[7], -50.0)];
    visible_solid.extend_from_slice(&FAR_SOLID_LINE[7..]);
    let reference = svg_grid(
        &[panel_document(&format!(
            "<path d=\"{}\" {dashed}/><path d=\"{}\" {dashed} stroke-dashoffset=\"{phase}\"/>{}",
            line_data(&[start, first_cut]),
            line_data(&[second_cut, end]),
            clipped(&format!(
                "<path d=\"{}\" {solid}/>",
                line_data(&visible_solid)
            ))
        ))],
        1,
    )
    .unwrap();
    let folder = tempfile::tempdir().unwrap();
    let exporter = FigureExporter::new();
    let raster = |plot: &designopt_plotting::SvgPlot, name: &str| {
        let path = folder.path().join(name);
        exporter.write_png(plot, &path, 1.0).unwrap();
        resvg::tiny_skia::Pixmap::load_png(&path).unwrap()
    };
    let (drawn, expected) = (
        raster(&figure, "figure.png"),
        raster(&reference, "reference.png"),
    );
    assert_eq!((drawn.width(), drawn.height()), (640, 579));
    assert_eq!((expected.width(), expected.height()), (640, 579));
    for data in figure.svg.split(" d=\"").skip(1) {
        let data = &data[..data.find('"').unwrap()];
        for token in data.split(|c: char| c.is_ascii_alphabetic() || c == ',' || c == ' ') {
            if !token.is_empty() {
                assert!(
                    token.parse::<f64>().unwrap().abs() <= 1920.0,
                    "far coordinate {token} in {data}"
                );
            }
        }
    }
    // Dark pixels of the two dashed segments, near x = 100 and x = 400 in the top rows of the canvas.
    let dark = |x0: u32, x1: u32| {
        (0..120).any(|y| (x0..x1).any(|x| expected.pixel(x, y).unwrap().red() < 128))
    };
    assert!(dark(95, 106) && dark(394, 405));
    let differences: Vec<u8> = drawn
        .data()
        .chunks(4)
        .zip(expected.data().chunks(4))
        .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap())
        .filter(|difference| *difference > 2)
        .collect();
    assert!(
        differences.len() <= 8 && differences.iter().all(|d| *d <= 64),
        "pixel differences {differences:?}"
    );
}

/// A line between two distant points on opposite sides of the canvas keeps its visible part exactly.
///
/// Fixture: for the endpoint magnitudes m = 1e20 and m = 1e28 (the documented limit of exact clipping), a one-panel
/// `svg_grid` of a 640 x 579 document with one solid line (width 1.6) from (-m, -m) to (m, m): the line y = x. The reference draws
/// the same line from (-50, -50) to (700, 700); both cuts lie outside the canvas.
/// Expected: the grid SVG writes the line with every point on y = x within 0.002 (the three decimals of the written
/// path data) and no coordinate of magnitude above 1920 (three figure sides); the PNG copy at scale 1 shows the line
/// (more than 500 pixels darker than 128 in red); and no color channel of a pixel differs from the reference by more
/// than 2 of 255. Tolerance: the renderer computes the edges of the stroke in 32-bit floats from the drawn endpoints,
/// which differ between the two documents.
/// Regression: the crossing with a band edge was interpolated from the far endpoints, whose terms cancelled: the
/// line was clipped to `M-640,0L579,1219` instead of a piece of y = x, and the PNG copy showed none of it.
#[test]
fn distant_line_across_the_canvas_keeps_its_visible_part() {
    let solid = "fill=\"none\" stroke=\"#444444\" stroke-width=\"1.6\"";
    let folder = tempfile::tempdir().unwrap();
    let exporter = FigureExporter::new();
    let raster = |plot: &designopt_plotting::SvgPlot, name: &str| {
        let path = folder.path().join(name);
        exporter.write_png(plot, &path, 1.0).unwrap();
        resvg::tiny_skia::Pixmap::load_png(&path).unwrap()
    };
    let reference = svg_grid(
        &[panel_document(&format!(
            "<path d=\"M-50,-50L700,700\" {solid}/>"
        ))],
        1,
    )
    .unwrap();
    let expected = raster(&reference, "reference.png");
    for far in [1e20, 1e28] {
        let figure = svg_grid(
            &[panel_document(&format!(
                "<path d=\"{}\" {solid}/>",
                line_data(&[[-far, -far], [far, far]])
            ))],
            1,
        )
        .unwrap();
        let data = figure.svg.split(" d=\"").nth(1).unwrap();
        let data = &data[..data.find('"').unwrap()];
        let numbers: Vec<f64> = data
            .split(|c: char| c.is_ascii_alphabetic() || c == ',' || c == ' ')
            .filter(|token| !token.is_empty())
            .map(|token| token.parse().unwrap())
            .collect();
        assert!(numbers.len() >= 4, "{far}: {data}");
        for point in numbers.chunks(2) {
            assert!(
                (point[0] - point[1]).abs() <= 0.002,
                "{far}: point off y = x in {data}"
            );
            assert!(point[0].abs() <= 1920.0, "{far}: far coordinate in {data}");
        }
        let drawn = raster(&figure, "figure.png");
        let dark = (0..drawn.height())
            .flat_map(|y| (0..drawn.width()).map(move |x| (x, y)))
            .filter(|&(x, y)| drawn.pixel(x, y).unwrap().red() < 128)
            .count();
        assert!(dark > 500, "{far}: {dark} dark pixels");
        let largest = drawn
            .data()
            .iter()
            .zip(expected.data())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(largest <= 2, "{far}: largest channel difference {largest}");
    }
}
