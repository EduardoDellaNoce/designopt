//! Truss diagram layer and label styles override defaults in a fixed precedence, and only the
//! styles of drawn layers and labels are checked.
//! The stroke pattern names that cross the Python interface read back exactly.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use designopt_plotting::{
    AxesOptions, Camera3d, CompressionStyle, DesignOptError, FigureOptions, LinePattern, SvgPlot,
    TrussData, TrussLineStyle, TrussPlotOptions, TrussTextStyle, truss_diagnostic_svg,
};
use ndarray::{Array2, array};

/// Node rows of the fixture: a two-member truss in the plane.
fn fixture_nodes() -> Array2<f64> {
    array![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0]]
}

/// Displacement rows of the fixture, matching [`fixture_nodes`].
fn fixture_displacement() -> Array2<f64> {
    array![[0.0, 0.0], [0.0, 0.2], [0.0, 0.5]]
}

/// Borrow the two-member fixture with unequal areas 1 and 2, the displacement, and no responses.
fn fixture<'a>(nodes: &'a Array2<f64>, displacement: &'a Array2<f64>) -> TrussData<'a> {
    TrussData {
        node_positions: nodes.view(),
        connectivity: &[[0, 1], [1, 2]],
        cross_section_areas: Some(&[1.0, 2.0]),
        element_response: None,
        node_displacements: Some(displacement.view()),
    }
}

/// Parse the SVG document and return the attributes of every `name` element.
fn elements(plot: &SvgPlot, name: &str) -> Vec<BTreeMap<String, String>> {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    let mut found = Vec::new();
    loop {
        match reader.read_event().unwrap() {
            quick_xml::events::Event::Start(tag) | quick_xml::events::Event::Empty(tag) => {
                if tag.name().as_ref() == name.as_bytes() {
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
            }
            quick_xml::events::Event::Eof => break,
            _ => {}
        }
    }
    found
}

/// Return whether `element` carries every attribute of `expected` with the expected value.
fn has(element: &BTreeMap<String, String>, expected: &[(&str, &str)]) -> bool {
    expected
        .iter()
        .all(|(key, value)| element.get(*key).is_some_and(|found| found == value))
}

/// A layer style field wins over the shared field, which wins over the default, in 2D and 3D.
#[test]
fn layer_styles_override_shared_and_default_styles() {
    let (nodes, displacement) = (fixture_nodes(), fixture_displacement());
    let mut style = TrussPlotOptions {
        truss_options: TrussLineStyle {
            color: Some([0x11, 0x22, 0x33]),
            ..TrussLineStyle::default()
        },
        undeformed_options: TrussLineStyle {
            color: Some([0x22, 0x33, 0x44]),
            linestyle: Some(LinePattern::Dotted),
            ..TrussLineStyle::default()
        },
        deformed_options: TrussLineStyle {
            linewidth: Some(5.0),
            ..TrussLineStyle::default()
        },
        ..TrussPlotOptions::default()
    };
    for (camera, member_width) in [(None, "5.00"), (Some(Camera3d::default()), "5")] {
        style.camera = camera;
        let plot = truss_diagnostic_svg(
            &fixture(&nodes, &displacement),
            &style,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap();
        let paths = elements(&plot, "path");
        assert!(
            paths.iter().any(|path| has(
                path,
                &[
                    ("stroke", "#223344"),
                    // Three quarters of the deformed member width.
                    ("stroke-dasharray", "3.75 7.50"),
                    ("stroke-width", "3.75"),
                ]
            )),
            "styled undeformed reference missing"
        );
        assert!(
            paths.iter().any(|path| has(
                path,
                &[
                    ("stroke", "#112233"),
                    ("stroke-width", member_width),
                    ("stroke-linecap", "round"),
                ]
            )),
            "styled deformed members missing"
        );
        assert!(
            paths
                .iter()
                .all(|path| path.get("stroke").is_none_or(|color| color != "#4477aa")),
            "a default blue line remains"
        );
        // The explicit width replaces the area widths, so no area key may remain.
        assert!(!plot.svg.contains("smallest area"));
    }
}

/// `bar_number_options` sets the font size, color, and chip of member numbers in 2D and 3D.
#[test]
fn bar_number_style_sets_size_color_and_chip() {
    let (nodes, displacement) = (fixture_nodes(), fixture_displacement());
    let mut style = TrussPlotOptions {
        show_bar_numbers: true,
        bar_number_options: TrussTextStyle {
            fontsize: Some(16.0),
            color: Some([0x22, 0x33, 0x44]),
            bbox: false,
        },
        ..TrussPlotOptions::default()
    };
    for camera in [None, Some(Camera3d::default())] {
        style.camera = camera;
        let plot = truss_diagnostic_svg(
            &fixture(&nodes, &displacement),
            &style,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap();
        let numbers: Vec<_> = elements(&plot, "text")
            .into_iter()
            // 3D axis names also use size 16, so both attributes are checked on one element.
            .filter(|text| has(text, &[("font-size", "16"), ("fill", "#223344")]))
            .collect();
        assert_eq!(numbers.len(), 2);
        assert!(numbers.iter().all(|text| !text.contains_key("stroke")));
        assert!(
            !elements(&plot, "rect")
                .iter()
                .any(|rect| has(rect, &[("fill-opacity", "0.92")]))
        );
    }
}

/// A member without a finite response keeps its number, in 2D and in 3D.
#[test]
fn every_drawn_member_gets_its_number() {
    let (nodes, displacement) = (fixture_nodes(), fixture_displacement());
    let data = TrussData {
        element_response: Some(&[1.0, f64::NAN]),
        ..fixture(&nodes, &displacement)
    };
    let mut style = TrussPlotOptions {
        show_bar_numbers: true,
        bar_number_options: TrussTextStyle {
            fontsize: Some(17.0),
            ..TrussTextStyle::default()
        },
        ..TrussPlotOptions::default()
    };
    for camera in [None, Some(Camera3d::default())] {
        style.camera = camera;
        let plot = truss_diagnostic_svg(
            &data,
            &style,
            &FigureOptions::default(),
            &AxesOptions::default(),
        )
        .unwrap();
        let numbers = elements(&plot, "text")
            .into_iter()
            .filter(|text| has(text, &[("font-size", "17")]))
            .count();
        assert_eq!(numbers, 2);
    }
}

/// An invalid style of a layer or label that is not drawn is not an error.
#[test]
fn unused_truss_styles_are_not_checked() {
    let (nodes, displacement) = (fixture_nodes(), fixture_displacement());
    let data = TrussData {
        node_displacements: None,
        ..fixture(&nodes, &displacement)
    };
    let style = TrussPlotOptions {
        deformed_options: TrussLineStyle {
            linewidth: Some(0.0),
            ..TrussLineStyle::default()
        },
        bar_number_options: TrussTextStyle {
            fontsize: Some(0.0),
            ..TrussTextStyle::default()
        },
        ..TrussPlotOptions::default()
    };
    let plot = truss_diagnostic_svg(
        &data,
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    assert_eq!(plot.plotted, 2);
}

/// Style widths outside (0, 32] and member-number font sizes outside (0, 64] are input errors.
#[test]
fn invalid_truss_styles_are_input_errors() {
    let (nodes, displacement) = (fixture_nodes(), fixture_displacement());
    let data = fixture(&nodes, &displacement);
    let width_message = "truss line width must lie in (0,32]";
    for width in [0.0, 33.0, f64::NAN] {
        let line = TrussLineStyle {
            linewidth: Some(width),
            ..TrussLineStyle::default()
        };
        for style in [
            TrussPlotOptions {
                truss_options: line.clone(),
                ..TrussPlotOptions::default()
            },
            TrussPlotOptions {
                undeformed_options: line.clone(),
                ..TrussPlotOptions::default()
            },
            TrussPlotOptions {
                deformed_options: line.clone(),
                ..TrussPlotOptions::default()
            },
        ] {
            let result = truss_diagnostic_svg(
                &data,
                &style,
                &FigureOptions::default(),
                &AxesOptions::default(),
            );
            assert!(
                matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == width_message),
                "width {width}: {result:?}"
            );
        }
    }
    for size in [0.0, 64.5, f64::NAN] {
        let style = TrussPlotOptions {
            show_bar_numbers: true,
            bar_number_options: TrussTextStyle {
                fontsize: Some(size),
                ..TrussTextStyle::default()
            },
            ..TrussPlotOptions::default()
        };
        let result = truss_diagnostic_svg(
            &data,
            &style,
            &FigureOptions::default(),
            &AxesOptions::default(),
        );
        assert!(
            matches!(&result, Err(DesignOptError::InvalidInput(message)) if message == "truss label font size must lie in (0,64]"),
            "font size {size}: {result:?}"
        );
    }
}

/// The stroke pattern and compression style names round-trip, and other spellings are rejected.
#[test]
fn line_pattern_names_round_trip() {
    for (name, pattern) in [
        ("solid", LinePattern::Solid),
        ("dashed", LinePattern::Dashed),
        ("dotted", LinePattern::Dotted),
    ] {
        assert_eq!(pattern.as_str(), name);
        assert_eq!(LinePattern::from_name(name), Some(pattern));
    }
    assert_eq!(LinePattern::from_name("Solid"), Some(LinePattern::Solid));
    for name in ["--", ""] {
        assert_eq!(LinePattern::from_name(name), None);
    }
    for style in [
        CompressionStyle::Hollow,
        CompressionStyle::Dashed,
        CompressionStyle::Solid,
    ] {
        assert_eq!(CompressionStyle::from_name(style.as_str()), Some(style));
    }
    assert_eq!(CompressionStyle::from_name("--"), None);
}
