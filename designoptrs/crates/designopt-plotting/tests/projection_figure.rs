//! Behavior tests of the styled projection figure: layer order, interval guides, input errors,
//! and agreement with the DesignOptPy reference vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{
    BAD_COLOR, GOOD_COLOR, INFEASIBLE_RING_COLOR, NEUTRAL_COLOR, PURPLE, darker_color,
};
use designopt_plotting::{
    AxesOptions, DesignOptError, FigureOptions, ProjectionData, ProjectionStyle, SvgPlot,
    projection_svg,
};
use ndarray::{Array2, array};
use std::collections::BTreeMap;
use std::path::Path;

/// Six projection rows that cover every layer: valid, infeasible, violations, and model rejected.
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
    projection_svg(
        &data,
        style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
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

/// Parse the SVG document and return the attributes of every element, by name.
/// The key `#text` holds the text content that directly follows a start tag.
fn elements(plot: &SvgPlot) -> Vec<BTreeMap<String, String>> {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    let mut found: Vec<BTreeMap<String, String>> = Vec::new();
    let mut open = false;
    loop {
        let event = reader.read_event().unwrap();
        if let quick_xml::events::Event::Text(text) = &event
            && open
            && let Some(element) = found.last_mut()
        {
            element.insert(
                "#text".into(),
                String::from_utf8_lossy(text.as_ref()).into_owned(),
            );
        }
        open = matches!(event, quick_xml::events::Event::Start(_));
        match event {
            quick_xml::events::Event::Start(tag) | quick_xml::events::Event::Empty(tag) => {
                found.push(
                    tag.attributes()
                        .map(|attribute| {
                            let attribute = attribute.unwrap();
                            (
                                std::str::from_utf8(attribute.key.as_ref())
                                    .unwrap()
                                    .to_owned(),
                                std::str::from_utf8(&attribute.value).unwrap().to_owned(),
                            )
                        })
                        .collect(),
                );
            }
            quick_xml::events::Event::Eof => break,
            _ => {}
        }
    }
    found
}

/// An expected attribute value: a text, or a number within 0.01.
enum Value<'a> {
    Text(&'a str),
    Number(f64),
}

/// Count the elements that carry every expected attribute.
fn count(plot: &SvgPlot, expected: &[(&str, Value)]) -> usize {
    elements(plot)
        .iter()
        .filter(|element| {
            expected.iter().all(|(key, value)| {
                element.get(*key).is_some_and(|found| match value {
                    Value::Text(text) => found == text,
                    Value::Number(number) => found
                        .parse::<f64>()
                        .is_ok_and(|found| (found - number).abs() <= 0.01),
                })
            })
        })
        .count()
}

/// The legend lists the valid layer first, then infeasible, requirements, and rejected, with their row counts.
#[test]
fn projection_layers_follow_the_reference_order() {
    let plot = draw(&fixture(), &two_colors()).unwrap();
    assert_eq!(plot.plotted, 6);
    assert_eq!(plot.skipped, 0);
    let labels = [
        "valid design (1)",
        "physically infeasible (2)",
        "violates requirement 1 (1)",
        "violates requirement 2 (1)",
        "violates requirement 3 (1)",
        "model rejected (1)",
    ];
    let positions: Vec<usize> = labels
        .iter()
        .map(|label| plot.svg.find(label).unwrap_or_else(|| panic!("no {label}")))
        .collect();
    assert!(positions.windows(2).all(|w| w[0] < w[1]), "legend order");
    for color in [
        INFEASIBLE_RING_COLOR,
        BAD_COLOR,
        PURPLE,
        NEUTRAL_COLOR,
        GOOD_COLOR,
    ] {
        assert!(plot.svg.contains(&hex(color)), "no {}", hex(color));
    }
}

/// The key names the valid layer without a valid row, and `box_shares` lists the classes in the box.
#[test]
fn key_lists_the_empty_valid_layer_and_the_box_shares() {
    let mut fixture = fixture();
    fixture.good = [false; 6];
    let plain = draw(&fixture, &two_colors()).unwrap().svg;
    assert!(plain.contains("valid design (0)"));
    assert!(!plain.contains("Inside the box"));
    let style = ProjectionStyle {
        box_shares: Some("Inside the box".into()),
        ..two_colors()
    };
    let svg = draw(&fixture, &style).unwrap().svg;
    // Rows 2, 3, and 6 lie inside the box: one infeasible row and two requirement violations.
    for text in [
        "Inside the box: 3 rows",
        "valid design: 0 %",
        "physically infeasible: 33 %",
        "violates requirement 2: 0 %",
    ] {
        assert!(svg.contains(&format!(">{text}</text>")), "{text}");
    }
}

/// `plot_intervals` switches the four dashed guides, whose default widths are in points.
#[test]
fn interval_guides_follow_plot_intervals() {
    // Points convert at 100/72 pixels per point: 1.2 points are 1.67 pixels, 1.8 points 2.50.
    let with = draw(&fixture(), &two_colors()).unwrap();
    let interval = "#888888";
    assert_eq!(count(&with, &[("#text", Value::Text("box intervals"))]), 1);
    assert_eq!(
        count(
            &with,
            &[
                ("stroke", Value::Text(interval)),
                ("stroke-width", Value::Number(1.67))
            ]
        ),
        5,
        "four guides of 1.2 points and one key"
    );
    let box_color = hex(darker_color(designopt_plotting::style::BLUE, 0.7));
    assert_eq!(
        count(
            &with,
            &[
                ("stroke", Value::Text(&box_color)),
                ("stroke-width", Value::Number(2.5))
            ]
        ),
        2,
        "the box of 1.8 points and its key"
    );
    assert_eq!(
        count(
            &with,
            &[
                ("stroke", Value::Text("#ffffff")),
                ("stroke-width", Value::Number(5.0))
            ]
        ),
        1,
        "the under-stroke of 3.6 points"
    );
    let without = draw(
        &fixture(),
        &ProjectionStyle {
            plot_intervals: false,
            ..two_colors()
        },
    )
    .unwrap();
    assert_eq!(
        count(&without, &[("#text", Value::Text("box intervals"))]),
        0
    );
    assert_eq!(count(&without, &[("stroke", Value::Text(interval))]), 0);
}

/// Marker area, edge width, and opacity overrides replace the layer defaults.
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
    // An area of 144 square points is a radius of 8.33 pixels; 2.16 points are 3 pixels.
    let ring = hex(INFEASIBLE_RING_COLOR);
    let ring = [
        ("r", Value::Number(8.33)),
        ("fill", Value::Text("none")),
        ("stroke", Value::Text(&ring)),
        ("stroke-width", Value::Number(3.0)),
        ("opacity", Value::Number(0.35)),
    ];
    assert_eq!(count(&plot, &ring), 2, "two infeasible rows");
    let good = hex(GOOD_COLOR);
    let dot = [
        ("fill", Value::Text(&good)),
        ("stroke", Value::Text(&good)),
        ("stroke-width", Value::Number(2.5)),
    ];
    assert!(count(&plot, &dot) > 0, "outlined valid circle");
    assert_eq!(
        count(&plot, &[("stroke-opacity", Value::Number(0.4))]),
        5,
        "four guides and one key"
    );
}

/// An open or stroke mark of zero edge width draws nothing, in the plot and the legend key.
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
    for color in [INFEASIBLE_RING_COLOR, BAD_COLOR, PURPLE] {
        assert!(!plot.svg.contains(&hex(color)), "a mark in {}", hex(color));
    }
    assert!(plot.svg.contains(&hex(GOOD_COLOR)), "the valid dot stays");
}

/// A plus or cross takes the face paint, so an unfilled one draws no stroke.
#[test]
fn stroke_marks_take_the_face_paint() {
    use designopt_plotting::MarkerOptions;
    let color = [0x00, 0x99, 0xcc];
    let style = ProjectionStyle {
        bad_options: MarkerOptions {
            color: Some(color),
            filled: Some(false),
            ..MarkerOptions::default()
        },
        ..two_colors()
    };
    let plot = draw(&fixture(), &style).unwrap();
    assert_eq!((plot.plotted, plot.skipped), (6, 0));
    for label in [
        "violates requirement 1 (1)",
        "violates requirement 2 (1)",
        "model rejected (1)",
    ] {
        assert!(plot.svg.contains(label), "no {label}");
    }
    assert!(
        !plot.svg.contains("stroke-linecap=\"round\""),
        "a cross or plus stroke"
    );
    // The open triangle of requirement 2 and the open square of requirement 3, each in the plot
    // and in its legend key.
    let stroke = hex(color);
    let open = [
        ("fill", Value::Text("none")),
        ("stroke", Value::Text(&stroke)),
    ];
    assert_eq!(count(&plot, &open), 4, "open shapes");
}

/// The text options set the axis-label and legend sizes in points.
#[test]
fn text_options_set_the_axis_label_and_legend_sizes() {
    use designopt_plotting::{LegendOptions, TextOptions};
    let labeled = ProjectionStyle {
        axes_labels: Some(["first".into(), "second".into()]),
        ..two_colors()
    };
    let styled = draw(
        &fixture(),
        &ProjectionStyle {
            axis_label_options: TextOptions {
                font_size: Some(18.0),
                color: Some([0x12, 0x34, 0x56]),
            },
            legend_options: LegendOptions {
                font_size: Some(12.0),
            },
            ..labeled.clone()
        },
    )
    .unwrap();
    // 18 points are 25 pixels and 12 points 16.67 pixels at 100/72 pixels per point.
    for label in ["first", "second"] {
        let text = [
            ("#text", Value::Text(label)),
            ("font-size", Value::Number(25.0)),
            ("fill", Value::Text("#123456")),
        ];
        assert_eq!(count(&styled, &text), 1, "no styled {label}");
    }
    let legend = [
        ("#text", Value::Text("valid design (1)")),
        ("font-size", Value::Number(16.67)),
    ];
    assert_eq!(count(&styled, &legend), 1, "legend entry of 12 points");
    let plain = draw(&fixture(), &labeled).unwrap();
    // Axis labels take the label size of the figure, written with two decimals (15.28).
    let label_size = FigureOptions::default().label_font_size;
    for label in ["first", "second"] {
        let text = [
            ("#text", Value::Text(label)),
            ("font-size", Value::Number(label_size)),
        ];
        assert_eq!(count(&plain, &text), 1, "no {label} at the label size");
    }
    assert_eq!(
        count(&plain, &[("#text", Value::Text("valid design (1)"))]),
        1
    );
    assert_eq!(count(&plain, &[("font-size", Value::Number(16.67))]), 0);
    let error = draw(
        &fixture(),
        &ProjectionStyle {
            legend_options: LegendOptions {
                font_size: Some(0.0),
            },
            ..labeled
        },
    )
    .unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message == "font sizes must be finite and positive"),
        "{error}"
    );
}

/// An empty requirement palette is an input error.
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

/// The projection rejects a scale that is not linear.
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
    let options = FigureOptions::default();
    let options_axes = AxesOptions {
        y_scale: designopt_plotting::AxisScale::Log,
        ..AxesOptions::default()
    };
    let error =
        projection_svg(&data, &ProjectionStyle::default(), &options, &options_axes).unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message.contains("linear axes only")),
        "{error}"
    );
}

/// The layers, rows, and labels match DesignOptPy `plot_projection`; colors agree within 1.
#[test]
fn projection_layers_match_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G022-projection-layers.json");
    let vectors: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let plot = draw(&fixture(), &two_colors()).unwrap();
    let native_colors = [
        INFEASIBLE_RING_COLOR,
        BAD_COLOR,
        PURPLE,
        PURPLE,
        NEUTRAL_COLOR,
        GOOD_COLOR,
    ];
    let layers = vectors["cases"][0]["layers"].as_array().unwrap();
    assert_eq!(layers.len(), native_colors.len());
    // The legend lists the valid layer, the last one, first.
    let mut listed: Vec<_> = layers.iter().zip(native_colors).collect();
    listed.rotate_right(1);
    let mut last = 0;
    for (layer, native) in listed {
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

/// The projection grid draws the caption notes of the style, as the single projection does.
#[test]
fn projection_grid_draws_the_style_notes() {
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
    let style = ProjectionStyle {
        notes: vec!["caption note of the grid".into()],
        ..two_colors()
    };
    let labels = [
        ["x1".to_string(), "x2".to_string()],
        ["x3".to_string(), "x4".to_string()],
    ];
    let svg = ProjectionData::grid_svg(
        &[data.clone(), data],
        &labels,
        2,
        "",
        &style,
        &FigureOptions::default(),
    )
    .unwrap()
    .svg;
    assert!(svg.contains("caption note of the grid"));
}
