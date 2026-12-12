//! PNG copies of SVG figures, also with far-out coordinates, and the names of the figure formats.
//! Run with `cargo test -p designopt-plotting --features figure-export`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::BLUE;
use designopt_plotting::{
    AxesOptions, CoordinateOrder, DesignOptError, FigureExporter, FigureFormat, FigureOptions,
    Series2d, SeriesStyle, diagnostic_svg, svg_grid,
};

/// The default PNG scale keeps 2 pixels per SVG pixel inside 600-1000 shorter-side pixels and meets the bounds otherwise.
#[test]
fn default_png_scale_puts_the_shorter_side_in_range() {
    let folder = tempfile::tempdir().unwrap();
    let exporter = FigureExporter::new();
    // A blank document of each size: in range at scale 2, too small, and too large.
    for (size, raster) in [
        ([400, 300], [800, 600]),
        ([340, 210], [972, 600]),
        ([960, 640], [1500, 1000]),
    ] {
        let plot = designopt_plotting::SvgPlot {
            svg: format!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{0}\" height=\"{1}\" viewBox=\"0 0 {0} {1}\"></svg>",
                size[0], size[1]
            ),
            plotted: 0,
            skipped: 0,
            hidden_back_faces: 0,
        };
        let path = folder.path().join("default.png");
        assert_eq!(exporter.write_png(&plot, &path, None).unwrap(), raster);
    }
}

/// The exporter writes a PNG of the figure size times the scale, and format names follow the build.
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
        &FigureOptions {
            title: "Export check".into(),
            width: 400,
            height: 300,
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    )
    .unwrap();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("figure.png");
    let exporter = FigureExporter::new();
    assert_eq!(
        exporter.write_png(&plot, &path, Some(1.5)).unwrap(),
        [600, 450]
    );
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']));
    // The IHDR chunk follows the signature: length, type, then width and height as big-endian 32-bit integers.
    assert_eq!(&bytes[12..16], b"IHDR");
    let side = |offset: usize| u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap());
    assert_eq!((side(16), side(20)), (600, 450));
    let rejected = folder.path().join("rejected.png");
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            exporter.write_png(&plot, &rejected, Some(scale)),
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

/// Return a 640 x 579 pixel document with a white background and the given drawing.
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

/// The solid line on which the renderer panicked: 19 points from far above down to the data area.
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

/// A dashed line through a far point writes a PNG copy whose pixels match its visible picture.
#[test]
fn dashed_line_through_a_far_point_writes_its_visible_picture() {
    // The reference draws only the visible picture: the far points are cut at y = -50, above the
    // canvas, and the second dashed segment continues the dash phase of the original line.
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
        exporter.write_png(plot, &path, Some(1.0)).unwrap();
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
    // The renderer places dash ends in 32-bit floats and samples four rows per pixel.
    // A dash end can move one row, which changes a pixel by at most 64.
    // A shifted dash pattern or a bent line changes dozens of pixels.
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

/// A line between distant points on opposite sides of the canvas keeps its visible part exactly.
#[test]
fn distant_line_across_the_canvas_keeps_its_visible_part() {
    let solid = "fill=\"none\" stroke=\"#444444\" stroke-width=\"1.6\"";
    let folder = tempfile::tempdir().unwrap();
    let exporter = FigureExporter::new();
    let raster = |plot: &designopt_plotting::SvgPlot, name: &str| {
        let path = folder.path().join(name);
        exporter.write_png(plot, &path, Some(1.0)).unwrap();
        resvg::tiny_skia::Pixmap::load_png(&path).unwrap()
    };
    // The reference draws the same line y = x with both cuts outside the canvas.
    // 1e28 is the documented limit of exact clipping.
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
        // The renderer computes stroke edges in 32-bit floats from endpoints that differ.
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
