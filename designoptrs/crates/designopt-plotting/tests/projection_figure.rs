//! Behavior tests of the styled projection figure: layer order, interval guides, input errors,
//! and agreement with the DesignOptPy reference vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{BAD_COLOR, GOOD_COLOR, NEUTRAL_COLOR, PURPLE, darker_color};
use designopt_plotting::{
    DesignOptError, PlotOptions, ProjectionData, ProjectionStyle, SvgPlot, projection_svg,
};
use ndarray::{Array2, array};
use std::path::Path;

/// Six rows: valid; physically infeasible only; violates requirement 0; violates requirement 1
/// and is infeasible; model rejected; violates requirement 2. Design space `[0, 1]^2`, solution
/// box `[0.2, 0.7] x [0.25, 0.75]`.
struct Fixture {
    points: Array2<f64>,
    good: [bool; 6],
    feasible: [bool; 6],
    rejected: [bool; 6],
    violated: [Option<usize>; 6],
}

/// Return the six-row fixture.
fn fixture() -> Fixture {
    Fixture {
        points: array![
            [0.1, 0.1],
            [0.2, 0.3],
            [0.4, 0.5],
            [0.6, 0.2],
            [0.8, 0.9],
            [0.5, 0.7]
        ],
        good: [true, true, false, false, false, false],
        feasible: [true, false, true, false, true, true],
        rejected: [false, false, false, false, true, false],
        violated: [None, None, Some(0), Some(1), None, Some(2)],
    }
}

/// Draw the fixture with a style.
fn draw(fixture: &Fixture, style: &ProjectionStyle) -> designopt_plotting::Result<SvgPlot> {
    let data = ProjectionData {
        points: fixture.points.view(),
        is_good: &fixture.good,
        is_physically_feasible: &fixture.feasible,
        model_rejected: &fixture.rejected,
        violated_requirement: &fixture.violated,
        design_lower: [0.0, 0.0],
        design_upper: [1.0, 1.0],
        box_lower: [0.2, 0.25],
        box_upper: [0.7, 0.75],
        physical_feasibility_required: true,
    };
    projection_svg(&data, style, &PlotOptions::default())
}

/// The style of the fixture: two requirement colors, so requirement 2 takes the last one.
fn two_colors() -> ProjectionStyle {
    ProjectionStyle {
        requirement_colors: vec![BAD_COLOR, PURPLE],
        ..ProjectionStyle::default()
    }
}

/// Return the hexadecimal text of a color.
fn hex(color: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", color[0], color[1], color[2])
}

/// The layers follow the order infeasible, requirements, rejected, valid; the legend names each
/// with its row count; every row with finite coordinates counts once. Fixture: [`fixture`].
///
/// Regression: a hidden or merged layer.
#[test]
fn projection_layers_follow_the_reference_order() {
    let plot = draw(&fixture(), &two_colors()).unwrap();
    assert_eq!(plot.plotted, 6);
    assert_eq!(plot.skipped, 0);
    let labels = [
        "physically infeasible (2)",
        "violates requirement 1 (1)",
        "violates requirement 2 (1)",
        "violates requirement 3 (1)",
        "model rejected (1)",
        "valid design (1)",
    ];
    let positions: Vec<usize> = labels
        .iter()
        .map(|label| plot.svg.find(label).unwrap_or_else(|| panic!("no {label}")))
        .collect();
    assert!(positions.windows(2).all(|w| w[0] < w[1]), "legend order");
    for color in [
        darker_color(BAD_COLOR, 0.75),
        BAD_COLOR,
        PURPLE,
        NEUTRAL_COLOR,
        GOOD_COLOR,
    ] {
        assert!(plot.svg.contains(&hex(color)), "no {}", hex(color));
    }
}

/// `plot_intervals` draws the four dashed guides and names them; without it, none.
///
/// Regression: guides drawn although switched off, or lost.
#[test]
fn interval_guides_follow_plot_intervals() {
    let with = draw(&fixture(), &two_colors()).unwrap();
    assert!(with.svg.contains("box intervals"));
    assert_eq!(
        with.svg.matches("stroke=\"#888888\"").count(),
        5,
        "four guides and one key"
    );
    let without = draw(
        &fixture(),
        &ProjectionStyle {
            plot_intervals: false,
            ..two_colors()
        },
    )
    .unwrap();
    assert!(!without.svg.contains("box intervals"));
    assert!(!without.svg.contains("stroke=\"#888888\""));
}

/// A marker area, an edge width, and an opacity replace the layer defaults, and a line opacity
/// fades the guides. Fixture: [`fixture`] with infeasible rings of area 144 square points (radius
/// 8.33 pixels), edge width 2.16 points (3 pixels), and opacity 0.35; valid circles with an edge
/// width of 1.8 points (2.5 pixels); guides at opacity 0.4.
///
/// Regression: the figure ignores these overrides, or a filled mark draws no outline for an
/// explicit edge width.
#[test]
fn marker_and_line_overrides_set_area_edge_width_and_opacity() {
    use designopt_plotting::style::MarkerShape;
    use designopt_plotting::{LineOptions, MarkerOptions};
    let style = ProjectionStyle {
        infeasible_options: MarkerOptions {
            area: Some(144.0),
            edge_width: Some(2.16),
            opacity: Some(0.35),
            ..MarkerOptions::default()
        },
        valid_options: MarkerOptions {
            shape: Some(MarkerShape::Circle),
            edge_width: Some(1.8),
            ..MarkerOptions::default()
        },
        interval_options: LineOptions {
            opacity: Some(0.4),
            ..LineOptions::default()
        },
        ..two_colors()
    };
    let plot = draw(&fixture(), &style).unwrap();
    let ring = format!(
        "r=\"8.33\" fill=\"#ffffff\" stroke=\"{}\" stroke-width=\"3.00\" opacity=\"0.35\"",
        hex(darker_color(BAD_COLOR, 0.75))
    );
    assert_eq!(plot.svg.matches(&ring).count(), 2, "two infeasible rows");
    let dot = format!(
        "fill=\"{0}\" stroke=\"{0}\" stroke-width=\"2.50\"/>",
        hex(GOOD_COLOR)
    );
    assert!(plot.svg.contains(&dot), "outlined valid circle");
    assert_eq!(
        plot.svg.matches("stroke-opacity=\"0.40\"").count(),
        5,
        "four guides and one key"
    );
}

/// An open shape or a stroke shape of zero edge width draws nothing, in the plot and in the legend
/// key, as Matplotlib draws a mark without face color and line width. The legend text and the
/// counts stay. Fixture: [`fixture`] with `edge_width` 0 for the open infeasible rings and for
/// every bad layer (a cross, an open triangle, an open square, and a plus sign).
///
/// Regression: a zero-width open mark draws an opaque white shape that covers the marks below it,
/// or a legend key of at least one pixel shows a mark that the plot does not draw.
#[test]
fn zero_width_open_and_stroke_marks_draw_nothing() {
    use designopt_plotting::MarkerOptions;
    let zero_width = MarkerOptions {
        edge_width: Some(0.0),
        ..MarkerOptions::default()
    };
    let style = ProjectionStyle {
        infeasible_options: zero_width.clone(),
        bad_options: zero_width,
        ..two_colors()
    };
    let plot = draw(&fixture(), &style).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (6, 0));
    for label in [
        "physically infeasible (2)",
        "violates requirement 1 (1)",
        "violates requirement 2 (1)",
        "violates requirement 3 (1)",
        "model rejected (1)",
        "valid design (1)",
    ] {
        assert!(plot.svg.contains(label), "no {label}");
    }
    for color in [darker_color(BAD_COLOR, 0.75), BAD_COLOR, PURPLE] {
        assert!(!plot.svg.contains(&hex(color)), "a mark in {}", hex(color));
    }
    assert!(plot.svg.contains(&hex(GOOD_COLOR)), "the valid dot stays");
}

/// An empty requirement palette is an input error.
///
/// Regression: a violated row drawn without a color.
#[test]
fn empty_requirement_colors_are_an_input_error() {
    let error = draw(
        &fixture(),
        &ProjectionStyle {
            requirement_colors: Vec::new(),
            ..ProjectionStyle::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message == "requirement_colors must contain at least one color"),
        "{error}"
    );
}

/// The projection draws linear axes only, so a logarithmic scale in `PlotOptions` is an input
/// error, as in every plot that does not honor the scales. Fixture: [`fixture`] with
/// `y_scale = AxisScale::Log`.
///
/// Regression: the figure ignores a requested scale silently.
#[test]
fn projection_rejects_a_scale_that_is_not_linear() {
    let fixture = fixture();
    let data = ProjectionData {
        points: fixture.points.view(),
        is_good: &fixture.good,
        is_physically_feasible: &fixture.feasible,
        model_rejected: &fixture.rejected,
        violated_requirement: &fixture.violated,
        design_lower: [0.0, 0.0],
        design_upper: [1.0, 1.0],
        box_lower: [0.2, 0.25],
        box_upper: [0.7, 0.75],
        physical_feasibility_required: true,
    };
    let options = PlotOptions {
        y_scale: designopt_plotting::AxisScale::Log,
        ..PlotOptions::default()
    };
    let error = projection_svg(&data, &ProjectionStyle::default(), &options).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message.contains("linear axes only")),
        "{error}"
    );
}

/// The layers, their rows, and their labels equal those of DesignOptPy `plot_projection`
/// (`G022-projection-layers.json`); colors agree within 1 per channel. Fixture: [`fixture`].
///
/// Regression: a layer, row, or color that differs from DesignOptPy.
#[test]
fn projection_layers_match_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G022-projection-layers.json");
    let vectors: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let plot = draw(&fixture(), &two_colors()).unwrap();
    let native_colors = [
        darker_color(BAD_COLOR, 0.75),
        BAD_COLOR,
        PURPLE,
        PURPLE,
        NEUTRAL_COLOR,
        GOOD_COLOR,
    ];
    let layers = vectors["cases"][0]["layers"].as_array().unwrap();
    assert_eq!(layers.len(), native_colors.len());
    let mut last = 0;
    for (layer, native) in layers.iter().zip(native_colors) {
        let rows = layer["rows"].as_array().unwrap().len();
        let label = format!("{} ({rows})", layer["label"].as_str().unwrap());
        let position = plot
            .svg
            .find(&label)
            .unwrap_or_else(|| panic!("no {label}"));
        assert!(position >= last, "{label} out of order");
        last = position;
        let text = layer["color"].as_str().unwrap();
        let reference: Vec<i32> = (0..3)
            .map(|k| i32::from_str_radix(&text[1 + 2 * k..3 + 2 * k], 16).unwrap())
            .collect();
        for (a, b) in native.iter().zip(&reference) {
            assert!(
                (i32::from(*a) - b).abs() <= 1,
                "{label}: {native:?} vs {text}"
            );
        }
        assert!(plot.svg.contains(&hex(native)));
    }
}
