//! Protect the PNG copies of SVG figures and the format names of the saved figures.
//! Run with `cargo test -p designopt-plotting --features figure-export`; the manifest builds this file only with the
//! feature (`required-features`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::BLUE;
use designopt_plotting::{
    CoordinateOrder, DesignOptError, FigureExporter, FigureFormat, PlotOptions, Series2d,
    SeriesStyle, diagnostic_svg,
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
