//! Protects the figure shape sizes: the golden-ratio landscape and portrait sizes, the square size,
//! the shape names, and the default plot size.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::PlotOptions;
use designopt_plotting::style::{FigureColumn, FigureShape, GOLDEN_RATIO, figure_size};

/// Every shape and width class gives its documented size: landscape 640 x 396 and 453 x 280,
/// square 480 x 480 and 453 x 453, portrait 525 x 850 and 453 x 733. A landscape width / height
/// and a portrait height / width differ from the golden ratio by at most the rounding of one
/// side to whole pixels (half a pixel over the other side).
///
/// Regression: a shape with a wrong ratio, a portrait figure above the 850-pixel cap, or a square
/// figure wider than its column.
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

/// The shape names round-trip, an unknown name gives `None`, the default plot size is the
/// full-width landscape size, and `PlotOptions::with_shape` takes the size of its shape.
///
/// Regression: a shape name that differs from DesignOptPy, or a default size that drifts from the
/// landscape shape.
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
    let default = PlotOptions::default();
    assert_eq!(
        [default.width, default.height],
        figure_size(FigureShape::Landscape, FigureColumn::Full)
    );
    let square = PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    assert_eq!([square.width, square.height], [480, 480]);
    square.validate().unwrap();
}
