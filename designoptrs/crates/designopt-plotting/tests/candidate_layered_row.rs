//! Behavior tests of the input checks of the layered candidate row.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{BLUE, MarkerShape};
use designopt_plotting::{
    AxesOptions, AxisScale, CandidateSliceData, FigureOptions, OverlayGeometry, OverlayLayer,
};

/// Return a two-dimensional slice with one region triangle.
fn slice() -> CandidateSliceData {
    CandidateSliceData {
        dimensions: vec![0, 1],
        envelope: vec![[0.0, 1.0], [0.0, 1.0]],
        filled_triangles: vec![[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0]]],
        ..CandidateSliceData::default()
    }
}

/// Return one marker layer with the given points.
fn markers(points: Vec<[f64; 2]>) -> OverlayLayer {
    OverlayLayer {
        label: "markers".into(),
        color: BLUE,
        geometry: OverlayGeometry::Markers {
            points,
            shape: MarkerShape::Circle,
            size: 6.0,
        },
    }
}

/// A logarithmic axis scale is an input error, because the row draws linear axes only.
#[test]
fn layered_row_rejects_a_scale_that_is_not_linear() {
    let data = slice();
    let axes = AxesOptions {
        x_scale: AxisScale::Log,
        ..AxesOptions::default()
    };
    let panels = [(&data, &[][..], "panel", &axes)];
    let error =
        CandidateSliceData::layered_row_svg(&panels, &[], "region", &FigureOptions::default())
            .unwrap_err();
    assert!(error.to_string().contains("linear axes only"));
}

/// Nonfinite layer points count toward `max_points` in the row total, as in one panel.
#[test]
fn layered_row_counts_nonfinite_layer_points_toward_max_points() {
    let data = slice();
    let layer = [markers(vec![[0.5, 0.5], [f64::NAN, 0.5]])];
    let axes = AxesOptions::default();
    let panels = [
        (&data, &layer[..], "first", &axes),
        (&data, &layer[..], "second", &axes),
    ];
    // Each panel has 3 region vertices and 2 layer points: 10 in all.
    let figure = |max_points| FigureOptions {
        max_points,
        ..FigureOptions::default()
    };
    assert!(CandidateSliceData::layered_row_svg(&panels, &[], "region", &figure(10)).is_ok());
    let error =
        CandidateSliceData::layered_row_svg(&panels, &[], "region", &figure(9)).unwrap_err();
    assert!(error.to_string().contains("exceeds max_points"));
}

/// Axis ends that no tick step fits are tick labels with a superscript power, not escaped markup.
#[test]
fn layered_row_end_tick_labels_are_not_escaped_markup() {
    for [low, high] in [
        [1e-310, 2e-310],
        [100_000.0, f64::from_bits(100_000f64.to_bits() + 1)],
    ] {
        let data = CandidateSliceData {
            dimensions: vec![0],
            envelope: vec![[low, high]],
            intervals: vec![[low, high]],
            ..CandidateSliceData::default()
        };
        let axes = AxesOptions {
            x_limits: Some((low, high)),
            ..AxesOptions::default()
        };
        let panels = [(&data, &[][..], "panel", &axes)];
        let svg =
            CandidateSliceData::layered_row_svg(&panels, &[], "region", &FigureOptions::default())
                .unwrap()
                .svg;
        assert!(
            !svg.contains("&lt;tspan"),
            "[{low:e}, {high:e}]: escaped tick markup"
        );
        assert!(
            svg.contains("×10<tspan"),
            "[{low:e}, {high:e}]: no power-form tick label"
        );
    }
}
