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

/// Tiles draw one titled panel per component, in the component's own variables.
///
/// Fixture: the box `[[0, 1, 10, 20], [1, 3, 12, 25]]` with the components `[0, 1]` and `[2, 3]`,
/// tiles with two columns. Expected: two nested panels, the titles "component 1" and "component 2",
/// the one-based axis names "x1" to "x4", two blue outlines, and two plotted boxes. Regression: a
/// wrong split of the design columns or missing titles.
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
        &PlotOptions::default(),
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

/// An overlay draws every component box on one pair of axes and needs one coordinate count.
///
/// Fixture: the box fixture as an overlay with variable names. Expected: one figure without nested
/// panels, two blue outlines, the names of the first component on the axes, the note
/// "boxes shown: 2; omitted as nonfinite: 0", and two plotted boxes. Components of two and one
/// coordinates are an input error. Regression: an overlay that splits into panels or mixes counts.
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
        &PlotOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    assert!(!plot.svg.contains("<svg x="));
    assert_eq!(plot.svg.matches(OUTLINE).count(), 2);
    let texts = texts(&plot);
    assert!(texts.iter().any(|text| text == "thickness 1 (mm)"));
    assert!(
        texts
            .iter()
            .any(|text| text == "boxes shown: 2; omitted as nonfinite: 0")
    );
    assert_eq!((plot.plotted, plot.skipped), (2, 0));
    assert!(matches!(
        component_boxes_svg(
            &LOWER,
            &UPPER,
            &[vec![0, 1], vec![2]],
            &[],
            &style,
            &PlotOptions::default(),
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Region tiles and overlays draw precomputed candidate slices of each component.
///
/// Fixture: two slices from `candidate_slice` over the bounds and envelope `[0, 1]²` with a box
/// classifier (score `max(0.2 - x, x - 0.8, 0.2 - y, y - 0.8)`, accepted where the score is at
/// most zero) and `step_size` 0.1. Expected: tiles with two panels and an overlay that both parse,
/// panel counts that sum the triangles of the slices, and an overlay that counts the same
/// triangles on one pair of axes. Regression: slice rendering in panels.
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
        &PlotOptions::default(),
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
        &PlotOptions::default(),
    )
    .unwrap();
    check_xml(&overlay);
    assert!(!overlay.svg.contains("<svg x="));
    assert_eq!((overlay.plotted, overlay.skipped), (triangles, 0));
}

/// Invalid layouts and options are input errors before the first panel.
///
/// Fixture: the box fixture with an index outside the box, a component of four indices, 65
/// one-coordinate components in tiles, a plot title in tile mode, a logarithmic axis, and
/// `columns` with an overlay. Regression: invalid or silently partial panels.
#[test]
fn component_figures_reject_invalid_layouts() {
    let tiles = ComponentPlotOptions::default();
    let options = PlotOptions::default();
    let rejected = |indices: &[Vec<usize>], style: &ComponentPlotOptions, options: &PlotOptions| {
        matches!(
            component_boxes_svg(&LOWER, &UPPER, indices, &[], style, options),
            Err(DesignOptError::InvalidInput(_))
        )
    };
    assert!(rejected(&[vec![0, 4]], &tiles, &options));
    assert!(rejected(&[vec![0, 1, 2, 3]], &tiles, &options));
    let many: Vec<Vec<usize>> = (0..65).map(|i| vec![i % 4]).collect();
    assert!(rejected(&many, &tiles, &options));
    let titled = PlotOptions {
        title: "element boxes".into(),
        ..PlotOptions::default()
    };
    assert!(rejected(&two_components(), &tiles, &titled));
    let logarithmic = PlotOptions {
        x_scale: AxisScale::Log,
        ..PlotOptions::default()
    };
    assert!(rejected(&two_components(), &tiles, &logarithmic));
    let overlay_columns = ComponentPlotOptions {
        overlay: true,
        columns: Some(2),
        ..ComponentPlotOptions::default()
    };
    assert!(rejected(&two_components(), &overlay_columns, &options));
}
