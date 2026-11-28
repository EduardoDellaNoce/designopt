//! Protects the figure text sizes, the text interpreter, the physical figure size, the rule that
//! an empty legend label gives no legend entry, and the rule that text sizes that cannot fit give
//! an input error.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    Camera3d, ColorCategory, CoordinateOrder, DesignOptError, LengthUnit, Line3d, LinePattern,
    MarkerOptions, ObjectiveProgressData, ObjectiveProgressOptions, PlotOptions,
    PopulationStageHistory, PopulationStageOptions, PopulationStageRecord, ProjectionData,
    ProjectionStyle, Scene3d, SceneLegendEntry, SceneSymbol, Series2d, SeriesStyle,
    TextInterpreter, box_history_svg, diagnostic_svg, history_svg, objective_progress_svg,
    population_stage_svg, projection_svg, scatter_matrix_svg, scatter_svg_colored, scene3d_svg,
};
use ndarray::{Array1, Array2, array};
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

/// Return the numeric attribute `name` of the first tag of `svg` that starts with `start`.
fn number_after(svg: &str, start: &str, name: &str) -> f64 {
    let at = svg.find(start).unwrap_or_else(|| panic!("no {start:?}"));
    let tag = &svg[at..at + svg[at..].find('>').expect("a closed tag")];
    let key = format!(" {name}=\"");
    let value = &tag[tag.find(&key).expect("the attribute") + key.len()..];
    value[..value.find('"').expect("a closing quote")]
        .parse()
        .expect("a number")
}

/// Return the nested panels of a scatter matrix in document order: the top of the data area in
/// panel coordinates (the clip rectangle) and the panel content.
fn matrix_panels(svg: &str) -> Vec<(f64, &str)> {
    svg.split("<svg x=\"")
        .skip(1)
        .map(|panel| {
            let panel = &panel[..panel.find("</svg>").expect("a panel end")];
            let clip = &panel[panel.find("<clipPath").expect("a data clip")..];
            (number_after(clip, "<rect", "y"), panel)
        })
        .collect()
}

/// Return the `<text ...>` element of `svg` whose content is `text`, from its opening tag on.
fn text_element<'s>(svg: &'s str, text: &str) -> &'s str {
    let end = svg
        .find(&format!(">{text}</text>"))
        .unwrap_or_else(|| panic!("no text {text:?}"));
    &svg[svg[..end].rfind("<text").expect("a text tag")..]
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
        let unchanged = PlotOptions::default();
        assert_eq!(
            (options.width, options.height),
            (unchanged.width, unchanged.height)
        );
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

/// The histogram captions of a full scatter matrix fit in the band above their data areas, and
/// the panels of one matrix row keep one data-area top. Fixture: two variables on a 1200 by 900
/// figure with `label_font_size` 16 (13-pixel captions) and 48 (39-pixel captions). Each caption
/// has the size `label_font_size * 13 / 16`, its baseline lies at least one caption size below
/// the panel top, its descenders (a quarter of the size) stay above the data area, and its data
/// area starts where that of the scatter panel in its row starts.
///
/// Regression: a fixed 26-pixel band that cut larger captions off at the panel top.
#[test]
fn histogram_captions_fit_above_the_data_area() {
    let samples = array![[0.0, 1.0], [1.0, 0.5], [2.0, 2.0], [0.5, 1.5]];
    let names = ["a".to_string(), "b".to_string()];
    for label in [16.0, 48.0] {
        let options = PlotOptions {
            width: 1200,
            height: 900,
            label_font_size: label,
            ..PlotOptions::default()
        };
        let svg = scatter_matrix_svg(samples.view(), &names, None, None, false, &options)
            .unwrap()
            .svg;
        // Scatter panels first, one per matrix row (a against b in the first row, b against a in
        // the second), then the histograms of a and b on the diagonal.
        let panels = matrix_panels(&svg);
        assert_eq!(panels.len(), 4);
        for (row, name) in ["a", "b"].into_iter().enumerate() {
            let (data_top, content) = panels[2 + row];
            let caption = text_element(content, &format!("histogram of {name}"));
            let baseline = number_after(caption, "<text", "y");
            let size = number_after(caption, "<text", "font-size");
            assert_eq!(size, label * 13.0 / 16.0, "{name}");
            assert!(baseline >= size, "{name}: baseline {baseline}, size {size}");
            assert!(
                baseline + 0.25 * size <= data_top,
                "{name}: data top {data_top}"
            );
            assert_eq!(data_top, panels[row].0, "{name}: data top of the row");
        }
    }
}

/// The count axis of a matrix histogram takes the axis text sizes. With `axes_font_size` 28 and
/// `label_font_size` 32, its numbers are 24 pixels (12/14 of the tick-label size) and its name
/// "count" 24 pixels (12/16 of the axis-label size); with the default sizes both stay 12 pixels.
/// The count texts are the nonempty muted texts of the histogram panels. Fixture: 40 samples of
/// two variables that take each value 0 to 9 four times, so the largest bin count is above 5.
///
/// Regression: count-axis numbers and name that followed `text_font_size` instead of their axis
/// categories.
#[test]
fn histogram_count_axis_follows_the_axis_text_sizes() {
    let samples = Array2::from_shape_fn((40, 2), |(r, c)| ((r * 7 + c * 3) % 10) as f64);
    let names = ["a".to_string(), "b".to_string()];
    for (axes, label, expected) in [(14.0, 16.0, 12.0), (28.0, 32.0, 24.0)] {
        let options = PlotOptions {
            axes_font_size: axes,
            label_font_size: label,
            ..PlotOptions::default()
        };
        let svg = scatter_matrix_svg(samples.view(), &names, None, None, false, &options)
            .unwrap()
            .svg;
        for (_, histogram) in &matrix_panels(&svg)[2..] {
            let muted: Vec<(f64, &str)> = histogram
                .split("<text ")
                .skip(1)
                .filter(|text| text.contains("fill=\"#555555\""))
                .map(|text| {
                    let tag = &text[..text.find('>').expect("a closed tag")];
                    let content = &text[tag.len() + 1..text.find("</text>").expect("an end tag")];
                    (
                        number_after(&format!("<text {tag}>"), "<text", "font-size"),
                        content,
                    )
                })
                // The emptied count note of the panel is not a count text.
                .filter(|(_, content)| !content.is_empty())
                .collect();
            let numbers = muted
                .iter()
                .filter(|(_, content)| content.parse::<u32>().is_ok())
                .count();
            assert!(numbers >= 2, "count numbers: {muted:?}");
            assert!(muted.iter().any(|(_, content)| *content == "count"));
            for (size, content) in muted {
                assert_eq!(size, expected, "{axes}, {label}: {content}");
            }
        }
    }
}

/// Text sizes that cannot fit give an input error before any SVG is written. Cases: a scatter
/// matrix with `text_font_size` 1e10 (bands beyond the 32768-pixel limit); a box history and an
/// objective progress figure with `title_font_size` 1e300 (title bands beyond the limit); and a
/// styled projection on the default 640 by 480 figure with `axes_font_size` 1000 (its data area
/// would start right of the figure) and `f64::MAX` (a nonfinite layout).
///
/// Regression: an integer overflow panic in the band arithmetic, or an SVG whose data area lies
/// outside the figure or has nonfinite coordinates.
#[test]
fn text_sizes_that_cannot_fit_are_input_errors() {
    let samples = array![[0.0, 1.0], [1.0, 0.5]];
    let names = ["a".to_string(), "b".to_string()];
    let matrix = scatter_matrix_svg(
        samples.view(),
        &names,
        None,
        None,
        false,
        &PlotOptions {
            text_font_size: 1e10,
            ..PlotOptions::default()
        },
    );
    assert!(
        matches!(&matrix, Err(DesignOptError::InvalidInput(m)) if m == "scatter matrix exceeds 32768 pixels per side"),
        "{matrix:?}"
    );

    let huge_title = PlotOptions {
        title: "Title".into(),
        title_font_size: 1e300,
        ..PlotOptions::default()
    };
    let (lower, upper) = (
        array![[0.0, 1.0], [0.5, 1.5]],
        array![[2.0, 3.0], [1.5, 2.5]],
    );
    let boxes = box_history_svg(lower.view(), upper.view(), &names, None, &huge_title);
    assert!(
        matches!(&boxes, Err(DesignOptError::InvalidInput(m)) if m == "box history exceeds 32768 pixels in height"),
        "{boxes:?}"
    );
    let path = array![[0.0, 0.0], [0.5, 0.2], [0.8, 0.6]];
    let (low, high) = (Array1::from_elem(2, -1.0), Array1::from_elem(2, 1.0));
    let progress = ObjectiveProgressData {
        path: path.view(),
        iterations: &[0, 1, 2],
        objective: &[4.0, 2.0, 1.0],
        lower: low.view(),
        upper: high.view(),
        populations: None,
        contours: &[],
    };
    let figure = objective_progress_svg(
        &progress,
        None,
        &ObjectiveProgressOptions::default(),
        &huge_title,
    );
    assert!(
        matches!(&figure, Err(DesignOptError::InvalidInput(m)) if m == "progress figure exceeds 32768 pixels per side"),
        "{figure:?}"
    );

    let points = array![[0.1, 0.2], [0.5, 0.6]];
    let data = ProjectionData {
        points: points.view(),
        is_good: &[true, false],
        is_physically_feasible: &[true, true],
        model_rejected: &[false, false],
        violated_requirement: &[None, Some(0)],
        design_lower: [0.0, 0.0],
        design_upper: [1.0, 1.0],
        box_lower: [0.2, 0.2],
        box_upper: [0.7, 0.7],
        physical_feasibility_required: true,
    };
    for axes in [1000.0, f64::MAX] {
        let options = PlotOptions {
            axes_font_size: axes,
            ..PlotOptions::default()
        };
        let projection = projection_svg(&data, &ProjectionStyle::default(), &options);
        assert!(
            matches!(&projection, Err(DesignOptError::InvalidInput(m)) if m.starts_with("figure is too small for its text sizes")),
            "{axes}: {projection:?}"
        );
    }
}

/// Return the left edge of the data area of each nested panel of a composed figure: the `x` of
/// the clip rectangle of its data area, in panel coordinates.
fn panel_data_lefts(svg: &str) -> Vec<f64> {
    svg.split("<svg x=\"")
        .skip(1)
        .map(|panel| {
            let clip = &panel[panel.find("-data\"><rect ").expect("a data clip")..];
            number_after(clip, "<rect", "x")
        })
        .collect()
}

/// The text options of a projection style replace the text sizes of the plot options, and
/// without them the plot options reach the projection. With `label_font_size` 32 and
/// `legend_font_size` 20 and no style text options, the axis labels are 30 pixels (15/16 of the
/// label size) and the legend entries 20 pixels. With `axis_label_options.font_size` 18 points
/// and `legend_options.font_size` 12 points, they are 25 and 16.67 pixels (100/72 pixels per
/// point) beside the same plot options.
///
/// Fixture: three projected rows, two valid and one that violates requirement 1, with the axis
/// labels "first" and "second". Sizes compare exactly.
/// Regression: the merge of the styled projection text options (P20) with the G197 text sizes
/// (P27): a style size that the plot options override, or plot option sizes that the
/// projection ignores (fixed 15-pixel axis labels and 14-pixel legend entries).
#[test]
fn projection_text_options_replace_the_plot_option_sizes() {
    use designopt_plotting::{LegendOptions, TextOptions};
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
    let labeled = ProjectionStyle {
        axes_labels: Some(["first".into(), "second".into()]),
        ..ProjectionStyle::default()
    };
    let options = PlotOptions {
        label_font_size: 32.0,
        legend_font_size: 20.0,
        ..PlotOptions::default()
    };
    let plain = texts(&projection_svg(&data, &labeled, &options).unwrap().svg);
    assert_eq!(size_of(&plain, "first"), Some(30.0));
    assert_eq!(size_of(&plain, "second"), Some(30.0));
    assert_eq!(size_of(&plain, "valid design (2)"), Some(20.0));
    let styled = ProjectionStyle {
        axis_label_options: TextOptions {
            font_size: Some(18.0),
            color: None,
        },
        legend_options: LegendOptions {
            font_size: Some(12.0),
        },
        ..labeled
    };
    let drawn = texts(&projection_svg(&data, &styled, &options).unwrap().svg);
    assert_eq!(size_of(&drawn, "first"), Some(25.0));
    assert_eq!(size_of(&drawn, "second"), Some(25.0));
    assert_eq!(size_of(&drawn, "valid design (2)"), Some(16.67));
}

/// The Bayesian history view draws the text sizes of its plot options: with `text_font_size` 24
/// and `label_font_size` 20, the lower panel title is 26 pixels (13/12 of the general size), the
/// vertical label "best objective" 20 pixels, and the count note 24 pixels. The default options
/// keep 13, 16, and 12 pixels.
///
/// Fixture: an initial value 0.8 and one record (iteration 1, objective 0.5, scores 0.3 and 0.2),
/// without the legend, so the label text is the vertical label. Sizes compare exactly.
/// Regression: the history view of P23, merged beside the G197 text sizes of P27, that kept the
/// fixed 13-, 16-, and 12-pixel texts of its two-panel layout.
#[test]
fn bayesian_history_text_follows_the_size_options() {
    use designopt_plotting::{
        BayesianFigureOptions, BayesianHistory, BayesianHistoryRecord, bayesian_history_svg,
    };
    let history = BayesianHistory {
        initial_objective_value: Some(0.8),
        records: vec![BayesianHistoryRecord {
            iteration: 1,
            objective_value: 0.5,
            predicted_improvement: vec![0.3, 0.2],
            acquisition_kind: designopt_plotting::BayesianScoreKind::Acquisition,
        }],
        n_iterations: 1,
    };
    let options = BayesianFigureOptions {
        include_legend: false,
    };
    let title = "largest acquisition value among the candidates of each iteration";
    for (plot, [title_size, label_size, note_size]) in [
        (PlotOptions::default(), [13.0, 16.0, 12.0]),
        (
            PlotOptions {
                text_font_size: 24.0,
                label_font_size: 20.0,
                ..PlotOptions::default()
            },
            [26.0, 20.0, 24.0],
        ),
    ] {
        let drawn = texts(&bayesian_history_svg(&history, &options, &plot).unwrap().svg);
        assert_eq!(size_of(&drawn, title), Some(title_size));
        assert_eq!(size_of(&drawn, "best objective"), Some(label_size));
        let note = drawn
            .iter()
            .find(|item| item.text.starts_with("points shown: "))
            .expect("count note");
        assert_eq!(note.size, Some(note_size));
    }
}

/// The notes of the progress views follow the general text size: with `text_font_size` 24, the
/// scale note of a symmetric logarithmic violation axis is 22 pixels (11/12 of the general size)
/// and the zoom caption of a static population view 26 pixels (13/12 of it). The default options
/// keep 11 and 13 pixels.
///
/// Fixture: a constraint run of five rows with objective `1e4` to `1` and violations `1e-2`,
/// `1e-3`, `1e-4`, `0` above a `1e-6` tolerance, which draws a symmetric logarithmic violation
/// axis; and one generation of four current and four next members of two variables inside a
/// 4 % window of `[-1, 1]^2`, which zooms the static view. Sizes compare exactly.
/// Regression: the P25 progress additions, merged beside the G197 text sizes of P27, that kept
/// their fixed 11- and 13-pixel notes.
#[test]
fn progress_notes_follow_the_general_text_size() {
    use designopt_plotting::{
        ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, PopulationFrame,
        PopulationProgressData, PopulationProgressOptions, constraint_progress_svg,
        population_progress_svg,
    };
    let path = array![[0.0, 0.0], [0.2, 0.1], [0.4, 0.2], [0.6, 0.3], [0.8, 0.4]];
    let records: Vec<ConstraintRecord> = [1e-2, 1e-3, 1e-4, 0.0]
        .iter()
        .enumerate()
        .map(|(k, &violation)| ConstraintRecord {
            path_row: k + 1,
            violation,
            feasible: violation <= 1e-6,
        })
        .collect();
    let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
    let constraint = ConstraintProgressData {
        path: path.view(),
        iterations: &[0, 1, 2, 3, 4],
        objective: &[1e4, 1e3, 1e2, 10.0, 1.0],
        records: &records,
        lower: lower.view(),
        upper: upper.view(),
        tolerance: Some(1e-6),
        contour: None,
        constraints: None,
    };
    let current = array![[0.10, 0.20], [0.11, 0.21], [0.12, 0.22], [0.13, 0.23]];
    let next = current.mapv(|v| v + 0.005);
    let frames = [PopulationFrame {
        iteration: 1,
        current: current.view(),
        next: next.view(),
    }];
    let population = PopulationProgressData {
        frames: &frames,
        initial_population: current.view(),
        lower: lower.view(),
        upper: upper.view(),
        method: "Population",
        contour: None,
    };
    for (text_font_size, [scale_size, caption_size]) in [(12.0, [11.0, 13.0]), (24.0, [22.0, 26.0])]
    {
        let plot = PlotOptions {
            text_font_size,
            ..PlotOptions::default()
        };
        let figure = constraint_progress_svg(
            &constraint,
            None,
            &ConstraintProgressOptions::default(),
            &plot,
        )
        .unwrap();
        let note = texts(&figure.svg)
            .into_iter()
            .find(|item| item.text.starts_with("scale: linear up to"))
            .expect("scale note");
        assert_eq!(note.size, Some(scale_size));
        let view = population_progress_svg(
            &population,
            None,
            &PopulationProgressOptions::default(),
            &plot,
        )
        .unwrap();
        let caption = texts(&view.svg)
            .into_iter()
            .find(|item| item.text.starts_with("axes zoomed to the designs in"))
            .expect("zoom caption");
        assert_eq!(caption.size, Some(caption_size));
    }
}

/// The stacked panels of a per-variable summary reserve their common left margin at the text
/// sizes of the plot options: with `axes_font_size` 28 and `label_font_size` 24, the three data
/// areas share one left edge, at least 20 pixels right of the shared edge at the default sizes.
///
/// Fixture: one variable with designs `[8, 4, 1]` at iterations `[0, 1, 2]` and bounds `[0, 10]`.
/// Regression: the P24 stack margin, merged beside the G197 text sizes of P27, computed with
/// 14-pixel tick labels and a 16-pixel label, so larger tick labels reach past the figure edge.
#[test]
fn summary_stack_margins_follow_the_text_sizes() {
    use designopt_plotting::{
        DesignHistoryData, DesignVariableSummaryPlotOptions, design_variable_summaries_svg,
    };
    let designs = array![[8.0], [4.0], [1.0]];
    let history = DesignHistoryData {
        iterations: &[0.0, 1.0, 2.0],
        designs: designs.view(),
        lower_bounds: &[0.0],
        upper_bounds: &[10.0],
    };
    let lefts = |plot: &PlotOptions| {
        let figures = design_variable_summaries_svg(
            &history,
            &DesignVariableSummaryPlotOptions::default(),
            plot,
        )
        .unwrap();
        panel_data_lefts(&figures[0].svg)
    };
    let standard = lefts(&PlotOptions::default());
    let large = lefts(&PlotOptions {
        axes_font_size: 28.0,
        label_font_size: 24.0,
        ..PlotOptions::default()
    });
    assert_eq!(standard.len(), 3);
    assert_eq!(large.len(), 3);
    assert!(
        standard.iter().all(|&left| left == standard[0]),
        "{standard:?}"
    );
    assert!(large.iter().all(|&left| left == large[0]), "{large:?}");
    assert!(
        large[0] >= standard[0] + 20.0,
        "{large:?} against {standard:?}"
    );
}

/// Member numbers without their own font size take the general text size, in a planar figure
/// and in a 3D scene: with `text_font_size` 20, the number "1" is 20 pixels; with the default
/// options, 12 pixels.
///
/// Fixture: a two-node truss, node 0 at the origin and node 1 movable along the first coordinate,
/// with the initial design `[1]`, member numbers on, and wall, loads, and axes off, once with two
/// and once with three coordinates.
/// Regression: the P28 truss structure figure, merged beside the G197 text sizes of P27, that
/// kept the fixed 12-pixel member numbers.
#[test]
fn truss_member_numbers_follow_the_general_text_size() {
    use designopt_plotting::{TrussStructureData, TrussStructureOptions, truss_structure_svg};
    let planar = array![[0.0, 0.0], [f64::NAN, 0.0]];
    let spatial = array![[0.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0]];
    let mut style = TrussStructureOptions {
        show_wall: false,
        show_loads: false,
        show_axes: false,
        ..TrussStructureOptions::default()
    };
    style.initial_options.show_bar_numbers = true;
    for nodes in [&planar, &spatial] {
        let data = TrussStructureData {
            initial_design: Some(&[1.0]),
            ..TrussStructureData::new(nodes.view(), &[[0, 1]])
        };
        for (text_font_size, expected) in [(12.0, 12.0), (20.0, 20.0)] {
            let plot = PlotOptions {
                text_font_size,
                ..PlotOptions::default()
            };
            let drawn = texts(&truss_structure_svg(&data, &style, &plot).unwrap().svg);
            assert_eq!(
                size_of(&drawn, "1"),
                Some(expected),
                "{} coordinates",
                nodes.ncols()
            );
        }
    }
}

/// The color key of the scalarized projection panels follows the interpreter: the scalar name
/// "f^2" reads as a power with `TextInterpreter::Tex` and stays `recorded f^2` with
/// `TextInterpreter::None`.
///
/// Fixture: three recorded rows of two objective columns (`[0, 1]`, `[0.25, 0.25]`, `[1, 0]`) with
/// the recorded scalars `[0.5, 0.25, 0.5]` and the scalar name "f^2".
/// Regression: the color-key label of the P24 projection panels, merged beside the interpreter of
/// P27, that always applied the power markup.
#[test]
fn scalarized_color_key_follows_the_interpreter() {
    use designopt_plotting::{
        ScalarizedObjectiveData, ScalarizedObjectivePlotOptions, scalarized_objectives_svg,
    };
    let base = array![[0.0, 1.0], [0.25, 0.25], [1.0, 0.0]];
    let data = ScalarizedObjectiveData {
        iterations: &[0.0, 1.0, 3.0],
        base_objectives: base.view(),
        scalar_objectives: &[0.5, 0.25, 0.5],
    };
    let style = ScalarizedObjectivePlotOptions {
        scalar_name: "f^2".into(),
        ..ScalarizedObjectivePlotOptions::default()
    };
    let draw = |interpreter: TextInterpreter| {
        let options = PlotOptions {
            interpreter,
            ..PlotOptions::default()
        };
        scalarized_objectives_svg(&data, &style, &options)
            .unwrap()
            .svg
    };
    assert!(
        draw(TextInterpreter::Tex)
            .contains("recorded f<tspan baseline-shift=\"super\" font-size=\"75%\">2</tspan>")
    );
    let literal = draw(TextInterpreter::None);
    assert!(!literal.contains("recorded f<tspan"));
    assert!(
        texts(&literal)
            .iter()
            .any(|item| item.text == "recorded f^2")
    );
}
