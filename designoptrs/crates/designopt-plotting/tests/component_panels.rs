//! Per-component box and region figures split a design by component into tiles or one overlay,
//! and reject invalid layouts before drawing. No windows are created.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_plotting::*;
use ndarray::{ArrayView2, array};

/// Check XML structure and reject nonfinite coordinates in numerical SVG attributes.
fn check_xml(plot: &SvgPlot) {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    loop {
        if reader.read_event().unwrap() == quick_xml::events::Event::Eof {
            break;
        }
    }
    for invalid in ["=\"NaN", "=\"inf", "=\"-inf"] {
        assert!(!plot.svg.contains(invalid));
    }
}

/// Return the text content of every `<text>` element, in document order.
fn texts(plot: &SvgPlot) -> Vec<String> {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    let mut texts = Vec::new();
    let mut inside = false;
    loop {
        match reader.read_event().unwrap() {
            quick_xml::events::Event::Start(element) if element.name().as_ref() == b"text" => {
                inside = true;
                texts.push(String::new());
            }
            quick_xml::events::Event::End(element) if element.name().as_ref() == b"text" => {
                inside = false;
            }
            quick_xml::events::Event::Text(text) if inside => {
                texts
                    .last_mut()
                    .expect("open text")
                    .push_str(&String::from_utf8_lossy(text.as_ref()));
            }
            quick_xml::events::Event::Eof => break,
            _ => {}
        }
    }
    texts
}

/// The box of the DesignOptPy test: two components of two coordinates each.
const LOWER: [f64; 4] = [0.0, 1.0, 10.0, 20.0];
/// Upper bounds of the box of the DesignOptPy test.
const UPPER: [f64; 4] = [1.0, 3.0, 12.0, 25.0];
/// The blue 2-pixel outline of one component box.
const OUTLINE: &str = "fill=\"none\" stroke=\"#4477aa\" stroke-width=\"2\"";

/// Return the layout `[[0, 1], [2, 3]]` of the box fixture.
fn two_components() -> Vec<Vec<usize>> {
    vec![vec![0, 1], vec![2, 3]]
}

/// Tiles draw one titled panel per component in that component's own variables.
#[test]
fn component_boxes_draw_one_panel_per_component() {
    let style = ComponentPlotOptions {
        columns: Some(2),
        ..ComponentPlotOptions::default()
    };
    let plot = component_boxes_svg(
        &LOWER,
        &UPPER,
        &two_components(),
        &[],
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    assert_eq!(plot.svg.matches("<svg x=").count(), 2);
    let texts = texts(&plot);
    for name in ["component 1", "component 2", "x1", "x2", "x3", "x4"] {
        assert!(texts.iter().any(|text| text == name), "{name} is missing");
    }
    assert_eq!(plot.svg.matches(OUTLINE).count(), 2);
    assert_eq!((plot.plotted, plot.skipped), (2, 0));
}

/// A tile grid of 3-D panels writes the note of a normalized camera once.
#[test]
fn normalized_camera_note_appears_once_per_grid() {
    let lower = [0.0; 6];
    let upper = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let style = ComponentPlotOptions {
        columns: Some(2),
        camera: Some(Camera3d {
            normalize_axes: true,
            ..Camera3d::default()
        }),
        ..ComponentPlotOptions::default()
    };
    let plot = component_boxes_svg(
        &lower,
        &upper,
        &[vec![0, 1, 2], vec![3, 4, 5]],
        &[],
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    assert_eq!(
        plot.svg.matches("each axis normalized separately").count(),
        1
    );
}

/// An overlay draws every component box on one pair of axes and needs one coordinate count.
#[test]
fn component_overlay_draws_every_component_on_one_axes() {
    let style = ComponentPlotOptions {
        overlay: true,
        ..ComponentPlotOptions::default()
    };
    let names: Vec<String> = ["thickness 1 (mm)", "modulus 1 (GPa)", "t2", "E2"]
        .map(String::from)
        .to_vec();
    let plot = component_boxes_svg(
        &LOWER,
        &UPPER,
        &two_components(),
        &names,
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    assert!(!plot.svg.contains("<svg x="));
    assert_eq!(plot.svg.matches(OUTLINE).count(), 2);
    let texts = texts(&plot);
    assert!(texts.iter().any(|text| text == "thickness 1 (mm)"));
    assert_eq!((plot.plotted, plot.skipped), (2, 0));
    assert!(matches!(
        component_boxes_svg(
            &LOWER,
            &UPPER,
            &[vec![0, 1], vec![2]],
            &[],
            &style,
            &FigureOptions::default(),
            &AxesOptions::default(),
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Region tiles and overlays draw precomputed candidate slices and count their triangles.
#[test]
fn component_regions_reuse_candidate_slices() {
    let unit = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let mut classifier = |rows: ArrayView2<'_, f64>| -> Result<(Vec<bool>, Vec<f64>)> {
        let scores: Vec<f64> = rows
            .rows()
            .into_iter()
            .map(|row| {
                (0.2 - row[0])
                    .max(row[0] - 0.8)
                    .max(0.2 - row[1])
                    .max(row[1] - 0.8)
            })
            .collect();
        Ok((scores.iter().map(|&s| s <= 0.0).collect(), scores))
    };
    let options = CandidatePlotOptions {
        step_size: Some(0.1),
        ..CandidatePlotOptions::default()
    };
    let slice = candidate_slice(
        &unit,
        &unit,
        &[0, 1],
        &[0.5, 0.5],
        &mut classifier,
        &options,
    )
    .unwrap();
    assert!(!slice.filled_triangles.is_empty());
    let slices = [slice.clone(), slice];
    let triangles: usize = slices.iter().map(|s| s.filled_triangles.len()).sum();
    let tiles = component_regions_svg(
        &slices,
        &[],
        &ComponentPlotOptions::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&tiles);
    assert_eq!(tiles.svg.matches("<svg x=").count(), 2);
    assert_eq!(tiles.plotted, triangles);
    let overlay = component_regions_svg(
        &slices,
        &[],
        &ComponentPlotOptions {
            overlay: true,
            ..ComponentPlotOptions::default()
        },
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&overlay);
    assert!(!overlay.svg.contains("<svg x="));
    assert_eq!((overlay.plotted, overlay.skipped), (triangles, 0));
}

/// Invalid layouts and options are input errors before the first panel.
#[test]
fn component_figures_reject_invalid_layouts() {
    let tiles = ComponentPlotOptions::default();
    let options = FigureOptions::default();
    let linear = AxesOptions::default();
    let rejected = |indices: &[Vec<usize>],
                    style: &ComponentPlotOptions,
                    figure: &FigureOptions,
                    axes: &AxesOptions| {
        matches!(
            component_boxes_svg(&LOWER, &UPPER, indices, &[], style, figure, axes),
            Err(DesignOptError::InvalidInput(_))
        )
    };
    assert!(rejected(&[vec![0, 4]], &tiles, &options, &linear));
    assert!(rejected(&[vec![0, 1, 2, 3]], &tiles, &options, &linear));
    let many: Vec<Vec<usize>> = (0..65).map(|i| vec![i % 4]).collect();
    assert!(rejected(&many, &tiles, &options, &linear));
    let titled = FigureOptions {
        title: "element boxes".into(),
        ..FigureOptions::default()
    };
    assert!(rejected(&two_components(), &tiles, &titled, &linear));
    let logarithmic = AxesOptions {
        x_scale: AxisScale::Log,
        ..AxesOptions::default()
    };
    assert!(rejected(&two_components(), &tiles, &options, &logarithmic));
    let overlay_columns = ComponentPlotOptions {
        overlay: true,
        columns: Some(2),
        ..ComponentPlotOptions::default()
    };
    assert!(rejected(
        &two_components(),
        &overlay_columns,
        &options,
        &linear
    ));
}
