//! Protects the figure text sizes, the text interpreter, the physical figure size, and the rule
//! that an empty legend label gives no legend entry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    Camera3d, ColorCategory, CoordinateOrder, DesignOptError, LengthUnit, Line3d, LinePattern,
    MarkerOptions, ObjectiveProgressData, ObjectiveProgressOptions, PlotOptions,
    PopulationStageHistory, PopulationStageOptions, PopulationStageRecord, ProjectionData,
    ProjectionStyle, Scene3d, SceneLegendEntry, SceneSymbol, Series2d, SeriesStyle,
    TextInterpreter, diagnostic_svg, history_svg, objective_progress_svg, population_stage_svg,
    projection_svg, scatter_matrix_svg, scatter_svg_colored, scene3d_svg,
};
use ndarray::{Array1, array};
use quick_xml::events::{BytesStart, Event};
use serde_json::Value;
use std::path::Path;

/// One drawn `<text>` element: its effective font size and its text content.
#[derive(Debug)]
struct DrawnText {
    /// Its own `font-size`, else the size of the nearest enclosing element that sets one.
    size: Option<f64>,
    /// The text of the element and its `<tspan>` children, still escaped.
    text: String,
}

/// Return the absolute `font-size` of an opening tag; a relative size ("75%") gives `None`.
fn own_size(tag: &BytesStart<'_>) -> Option<f64> {
    tag.attributes()
        .map(|attribute| attribute.unwrap())
        .find(|attribute| attribute.key.as_ref() == b"font-size")
        .and_then(|attribute| String::from_utf8_lossy(&attribute.value).parse().ok())
}

/// Parse a generated SVG document and return its text elements with their effective sizes. The
/// parse fails on malformed XML.
fn texts(svg: &str) -> Vec<DrawnText> {
    let mut reader = quick_xml::Reader::from_str(svg);
    // Inherited size of each open element, and the open text element, if any.
    let mut sizes: Vec<Option<f64>> = Vec::new();
    let mut open: Option<(usize, DrawnText)> = None;
    let mut found = Vec::new();
    loop {
        match reader.read_event().unwrap() {
            Event::Start(tag) => {
                let size = own_size(&tag).or(sizes.last().copied().flatten());
                sizes.push(size);
                if tag.name().as_ref() == b"text" && open.is_none() {
                    open = Some((
                        sizes.len(),
                        DrawnText {
                            size,
                            text: String::new(),
                        },
                    ));
                }
            }
            Event::Text(text) => {
                if let Some((_, drawn)) = open.as_mut() {
                    drawn.text.push_str(&String::from_utf8_lossy(text.as_ref()));
                }
            }
            Event::End(_) => {
                if open
                    .as_ref()
                    .is_some_and(|(depth, _)| *depth == sizes.len())
                {
                    found.push(open.take().unwrap().1);
                }
                sizes.pop();
            }
            Event::Eof => break,
            _ => {}
        }
    }
    found
}

/// Return the effective size of the first text element whose text is `text`.
fn size_of(drawn: &[DrawnText], text: &str) -> Option<f64> {
    drawn
        .iter()
        .find(|item| item.text == text)
        .unwrap_or_else(|| panic!("no text {text:?}"))
        .size
}

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return the options with the distinct test sizes: text 9, axes 10, label 11, title 13, legend 12.
fn sized(title: &str) -> PlotOptions {
    PlotOptions {
        title: title.into(),
        text_font_size: 9.0,
        axes_font_size: 10.0,
        label_font_size: 11.0,
        title_font_size: 13.0,
        legend_font_size: 12.0,
        ..PlotOptions::default()
    }
}

/// Return a diagnostic figure with a title, both axis labels, and two labeled curves, the second
/// with one missing value (so it also gets an "unavailable" legend entry).
fn curves(options: PlotOptions) -> designopt_plotting::SvgPlot {
    let curve = |label: &str, points: Vec<[f64; 2]>, color| Series2d {
        label: label.into(),
        points,
        color,
        style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
        dashed: false,
    };
    let series = [
        curve(
            "alpha",
            vec![[0.0, 1.0], [1.0, 2.0], [2.0, 1.5]],
            designopt_plotting::style::BLUE,
        ),
        curve(
            "beta",
            vec![[0.0, 0.5], [1.0, f64::NAN], [2.0, 0.8]],
            designopt_plotting::style::PURPLE,
        ),
    ];
    let options = PlotOptions {
        x_label: "step".into(),
        y_label: "value".into(),
        ..options
    };
    diagnostic_svg(&series, &[], &[], &options).unwrap()
}

/// Check the sizes of the five categories in a curve figure: the title, the two axis labels, every
/// tick label (a text that reads as a number), the two legend entries, and the count note.
fn assert_categories(drawn: &[DrawnText], [text, axes, label, title, legend]: [f64; 5]) {
    assert_eq!(size_of(drawn, "Sizes"), Some(title), "title");
    assert_eq!(size_of(drawn, "step"), Some(label), "horizontal label");
    assert_eq!(size_of(drawn, "value"), Some(label), "vertical label");
    let ticks: Vec<&DrawnText> = drawn
        .iter()
        .filter(|item| item.text.replace('\u{2212}', "-").parse::<f64>().is_ok())
        .collect();
    assert!(ticks.len() >= 4, "tick labels");
    assert!(
        ticks.iter().all(|item| item.size == Some(axes)),
        "tick labels"
    );
    assert_eq!(size_of(drawn, "alpha"), Some(legend), "legend entry");
    assert_eq!(size_of(drawn, "beta"), Some(legend), "legend entry");
    let note = drawn
        .iter()
        .find(|item| item.text.starts_with("data points shown: "))
        .expect("count note");
    assert_eq!(note.size, Some(text), "count note");
}

/// The size options reach each text category: a diagnostic figure with sizes 9 (text), 10
/// (axes), 11 (label), 13 (title), and 12 (legend) draws its title at 13, its axis labels at 11,
/// its tick labels at 10 (through the root group), its legend entries at 12, and its count note
/// at 9. The title check repeats for the titles of the other frames: `scatter_matrix_svg`,
/// `scene3d_svg`, `projection_svg`, `objective_progress_svg`, and `population_stage_svg` (title
/// lines 15/18 of the title size). Sizes compare exactly; the population title within `1e-12`.
///
/// Regression: a renderer, or a converted frame, that still writes a fixed text size and ignores
/// the size options.
#[test]
fn text_size_options_reach_each_text_category() {
    let drawn = texts(&curves(sized("Sizes")).svg);
    assert_categories(&drawn, [9.0, 10.0, 11.0, 13.0, 12.0]);

    let samples = array![[0.0, 1.0, 2.0], [1.0, 0.5, 1.5], [2.0, 2.0, 0.5]];
    let names = ["a".to_string(), "b".to_string(), "c".to_string()];
    let matrix = scatter_matrix_svg(samples.view(), &names, None, None, true, &sized("Matrix"));
    assert_eq!(size_of(&texts(&matrix.unwrap().svg), "Matrix"), Some(13.0));

    let scene = Scene3d {
        lines: vec![Line3d {
            points: [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            color: designopt_plotting::style::BLUE,
            width: 1.5,
            pattern: LinePattern::Solid,
        }],
        ..Scene3d::default()
    };
    let view = scene3d_svg(&scene, &Camera3d::default(), &sized("Scene")).unwrap();
    assert_eq!(size_of(&texts(&view.svg), "Scene"), Some(13.0));

    let points = array![[0.1, 0.2], [0.5, 0.6], [0.8, 0.3]];
    let data = ProjectionData {
        points: points.view(),
        is_good: &[true, false, true],
        is_physically_feasible: &[true, true, true],
        model_rejected: &[false, false, false],
        violated_requirement: &[None, Some(0), None],
        design_lower: [0.0, 0.0],
        design_upper: [1.0, 1.0],
        box_lower: [0.2, 0.2],
        box_upper: [0.7, 0.7],
        physical_feasibility_required: true,
    };
    let projection = projection_svg(&data, &ProjectionStyle::default(), &sized("Projection"));
    assert_eq!(
        size_of(&texts(&projection.unwrap().svg), "Projection"),
        Some(13.0)
    );

    let path = array![[0.0, 0.0], [0.5, 0.2], [0.8, 0.6]];
    let (lower, upper) = (Array1::from_elem(2, -1.0), Array1::from_elem(2, 1.0));
    let progress = ObjectiveProgressData {
        path: path.view(),
        iterations: &[0, 1, 2],
        objective: &[4.0, 2.0, 1.0],
        lower: lower.view(),
        upper: upper.view(),
        populations: None,
        contours: &[],
    };
    let figure = objective_progress_svg(
        &progress,
        None,
        &ObjectiveProgressOptions::default(),
        &sized("Progress"),
    );
    assert_eq!(
        size_of(&texts(&figure.unwrap().svg), "Progress"),
        Some(13.0)
    );

    let start = array![
        [0.8, 0.8],
        [0.4, 0.4],
        [0.6, 0.6],
        [-0.4, -0.4],
        [-0.6, -0.6]
    ];
    let donors = start.mapv(|v| 0.75 * v);
    let trials = start.mapv(|v| v / 2.0);
    let history = PopulationStageHistory {
        lower: lower.view(),
        upper: upper.view(),
        initial_population: None,
        final_population: None,
        records: vec![PopulationStageRecord::DifferentialEvolution {
            iteration: 1,
            starting_population: start.view(),
            donor_indices: &[[1, 2, 3], [2, 3, 4], [3, 4, 0], [4, 0, 1], [0, 1, 2]],
            donor_vectors: donors.view(),
            trial_vectors: trials.view(),
            accepted: &[true, false, true, false, true],
        }],
    };
    let stages = population_stage_svg(
        &history,
        None,
        None,
        &PopulationStageOptions::default(),
        &sized("Stages"),
    );
    let title = size_of(&texts(&stages.unwrap().svg), "Stages").expect("a title size");
    assert!((title - 13.0 * 15.0 / 18.0).abs() <= 1e-12, "{title}");
}

/// The default options keep the former figure text: the same curve figure draws its title at 18,
/// its axis labels at 16, its tick labels at 14, its legend entries at 14, and its count note at
/// 12 pixels. Exact.
///
/// Regression: the new options changing figures that use the defaults.
#[test]
fn default_text_sizes_keep_the_current_figure_text() {
    let options = PlotOptions {
        title: "Sizes".into(),
        ..PlotOptions::default()
    };
    let drawn = texts(&curves(options).svg);
    assert_categories(&drawn, [12.0, 14.0, 16.0, 18.0, 14.0]);
}

/// The interpreter decides the markup: with `TextInterpreter::Tex` the label "volume (m^3)" holds a
/// `baseline-shift="super"` power; with `TextInterpreter::None` its text is exactly
/// `volume (m^3)`. The shared names are `tex` and `none`; `latex` has no Rust counterpart.
///
/// Regression: markup applied when the caller asked for literal text.
#[test]
fn literal_interpreter_keeps_carets_as_text() {
    let label = |interpreter: TextInterpreter| {
        let options = PlotOptions {
            y_label: "volume (m^3)".into(),
            interpreter,
            ..PlotOptions::default()
        };
        history_svg(&[1.0, 2.0, 3.0], &options).unwrap().svg
    };
    assert!(
        label(TextInterpreter::Tex)
            .contains("volume (m<tspan baseline-shift=\"super\" font-size=\"75%\">3</tspan>)")
    );
    let literal = label(TextInterpreter::None);
    assert!(!literal.contains("baseline-shift"));
    assert!(
        texts(&literal)
            .iter()
            .any(|item| item.text == "volume (m^3)")
    );
    for interpreter in [TextInterpreter::Tex, TextInterpreter::None] {
        assert_eq!(
            TextInterpreter::from_name(interpreter.as_str()),
            Some(interpreter)
        );
    }
    assert_eq!(TextInterpreter::from_name("latex"), None);
}

/// Physical sizes convert at 96 pixels per inch: every `in`, `cm`, `mm`, and `pt` case of
/// `G197-figure-size-units.json` gives `width == round(96 size_inches[0])` and the same for the
/// height (exact; the `px` case is DesignOptPy only, whose pixel depends on the figure
/// resolution). `[2, 2]` cm (76 by 76 pixels), a nonpositive value, and a side above `u32::MAX`
/// pixels are input errors that leave `width` and `height` unchanged.
///
/// Regression: a wrong unit factor, a figure below the minimum size, or a huge size that
/// saturates silently.
#[test]
fn physical_figure_sizes_convert_at_96_pixels_per_inch() {
    let vector = reference_vector("G197-figure-size-units.json");
    let mut checked = 0;
    for case in vector["cases"].as_array().expect("cases") {
        if case["python_only"].as_bool() == Some(true) {
            continue;
        }
        let name = case["units"].as_str().expect("units");
        let units = LengthUnit::from_name(name).expect("a shared unit name");
        assert_eq!(units.as_str(), name);
        let value = |key: &str, i: usize| case[key][i].as_f64().expect("number");
        let mut options = PlotOptions::default();
        options
            .set_figure_size([value("size", 0), value("size", 1)], units)
            .unwrap();
        let expected = |i: usize| (value("size_inches", i) * 96.0).round() as u32;
        assert_eq!(
            (options.width, options.height),
            (expected(0), expected(1)),
            "{name}"
        );
        checked += 1;
    }
    assert_eq!(checked, 4);
    for (size, units) in [
        ([2.0, 2.0], LengthUnit::Centimeters),
        ([0.0, 4.0], LengthUnit::Inches),
        ([f64::NAN, 4.0], LengthUnit::Inches),
        ([1e9, 4.0], LengthUnit::Inches),
    ] {
        let mut options = PlotOptions::default();
        let result = options.set_figure_size(size, units);
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{size:?}"
        );
        assert_eq!((options.width, options.height), (640, 480));
    }
}

/// An empty legend label gives no legend entry: `scatter_svg_colored` with the categories
/// "good design" and "" lists one legend entry, a scene whose only legend entry has an empty
/// label draws no legend, and a projection layer with the label `Some("")` loses its entry. The
/// legend entries are found by their distinct 13-pixel legend size.
///
/// Regression: keys without text, such as " (2)", for an unlabeled category or entry.
#[test]
fn empty_legend_labels_add_no_legend_entry() {
    let options = PlotOptions {
        legend_font_size: 13.0,
        ..PlotOptions::default()
    };
    let legend = |svg: &str| -> Vec<String> {
        texts(svg)
            .into_iter()
            .filter(|item| item.size == Some(13.0))
            .map(|item| item.text)
            .collect()
    };
    let points = array![[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]];
    let good = designopt_plotting::style::GOOD_COLOR;
    let other = designopt_plotting::style::BLUE;
    let categories = [
        ColorCategory {
            color: good,
            label: "good design".into(),
        },
        ColorCategory {
            color: other,
            label: String::new(),
        },
    ];
    let plot =
        scatter_svg_colored(points.view(), &[good, other, other], &categories, &options).unwrap();
    assert_eq!(legend(&plot.svg), vec!["good design (1)".to_string()]);
    assert_eq!(plot.plotted, 3);

    let scene = Scene3d {
        lines: vec![Line3d {
            points: [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            color: other,
            width: 1.5,
            pattern: LinePattern::Solid,
        }],
        legend: vec![SceneLegendEntry {
            label: String::new(),
            color: other,
            symbol: SceneSymbol::Line,
        }],
        ..Scene3d::default()
    };
    let view = scene3d_svg(&scene, &Camera3d::default(), &options).unwrap();
    assert!(legend(&view.svg).is_empty());

    let rows = array![[0.1, 0.2], [0.5, 0.6]];
    let data = ProjectionData {
        points: rows.view(),
        is_good: &[true, true],
        is_physically_feasible: &[true, true],
        model_rejected: &[false, false],
        violated_requirement: &[None, None],
        design_lower: [0.0, 0.0],
        design_upper: [1.0, 1.0],
        box_lower: [0.2, 0.2],
        box_upper: [0.7, 0.7],
        physical_feasibility_required: true,
    };
    let unlabeled = ProjectionStyle {
        valid_options: MarkerOptions {
            label: Some(String::new()),
            ..MarkerOptions::default()
        },
        ..ProjectionStyle::default()
    };
    let labeled = legend(
        &projection_svg(&data, &ProjectionStyle::default(), &options)
            .unwrap()
            .svg,
    );
    let without = legend(&projection_svg(&data, &unlabeled, &options).unwrap().svg);
    assert_eq!(without.len() + 1, labeled.len());
    assert!(without.iter().all(|text| !text.starts_with(" (")));
}

/// Each of `0`, `-1`, NaN, and infinity in each of the five size fields is the input error
/// "font sizes must be finite and positive" of `PlotOptions::validate`.
///
/// Regression: nonfinite or nonpositive sizes reaching SVG attributes.
#[test]
fn invalid_text_sizes_are_rejected() {
    let fields: [fn(&mut PlotOptions) -> &mut f64; 5] = [
        |o| &mut o.text_font_size,
        |o| &mut o.axes_font_size,
        |o| &mut o.label_font_size,
        |o| &mut o.title_font_size,
        |o| &mut o.legend_font_size,
    ];
    for field in fields {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut options = PlotOptions::default();
            *field(&mut options) = value;
            assert!(
                matches!(options.validate(), Err(DesignOptError::InvalidInput(message)) if message == "font sizes must be finite and positive"),
                "{value}"
            );
        }
    }
}
