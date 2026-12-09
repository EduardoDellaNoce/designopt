//! Figure text sizes, the text interpreter, and physical figure sizes.
//! Also empty legend labels and text sizes that cannot fit.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    AxesOptions, Camera3d, ColorCategory, CoordinateOrder, DesignOptError, FigureOptions,
    LengthUnit, Line3d, LineLayer, LinePattern, MarkerOptions, MatrixLayout, MatrixPairs,
    ObjectiveProgressData, ObjectiveProgressOptions, PopulationStageHistory,
    PopulationStageOptions, PopulationStageRecord, ProjectionData, ProjectionStyle, Scene3d,
    SceneLegendEntry, SceneSymbol, Series2d, SeriesStyle, TextInterpreter, box_history_svg,
    diagnostic_svg, history_svg, objective_progress_svg, population_stage_svg, projection_svg,
    scatter_matrix_svg, scatter_svg_colored, scene3d_svg,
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

/// Parse an SVG document and return its text elements with their effective sizes.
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

/// Return the nested panels of a scatter matrix as (data-area top, panel content).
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
fn sized(title: &str) -> FigureOptions {
    FigureOptions {
        title: title.into(),
        text_font_size: 9.0,
        axes_font_size: 10.0,
        label_font_size: 11.0,
        title_font_size: 13.0,
        legend_font_size: 12.0,
        ..FigureOptions::default()
    }
}

/// Return a diagnostic figure with a title, axis labels, and two curves, one with a missing value.
fn curves(options: FigureOptions) -> designopt_plotting::SvgPlot {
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
    let axes = AxesOptions {
        x_label: "step".into(),
        y_label: "value".into(),
        ..AxesOptions::default()
    };
    diagnostic_svg(&series, &[], &[], &options, &axes).unwrap()
}

/// Assert the sizes of the title, axis labels, tick labels, legend entries, and count note (a note
/// at the legend size).
fn assert_categories(drawn: &[DrawnText], [axes, label, title, legend]: [f64; 4]) {
    let close =
        |size: Option<f64>, expected: f64| size.is_some_and(|s| (s - expected).abs() < 1e-9);
    assert!(close(size_of(drawn, "Sizes"), title), "title");
    assert!(close(size_of(drawn, "step"), label), "horizontal label");
    assert!(close(size_of(drawn, "value"), label), "vertical label");
    let ticks: Vec<&DrawnText> = drawn
        .iter()
        .filter(|item| item.text.replace('\u{2212}', "-").parse::<f64>().is_ok())
        .collect();
    assert!(ticks.len() >= 4, "tick labels");
    assert!(
        ticks.iter().all(|item| close(item.size, axes)),
        "tick labels"
    );
    assert!(close(size_of(drawn, "alpha"), legend), "legend entry");
    assert!(close(size_of(drawn, "beta"), legend), "legend entry");
    let note = drawn
        .iter()
        .find(|item| item.text.starts_with("data points shown: "))
        .expect("count note");
    assert!(close(note.size, legend), "count note at the legend size");
}

/// The size options reach each text category and the titles of the other figure frames.
#[test]
fn text_size_options_reach_each_text_category() {
    let drawn = texts(&curves(sized("Sizes")).svg);
    assert_categories(&drawn, [10.0, 11.0, 13.0, 12.0]);

    let samples = array![[0.0, 1.0, 2.0], [1.0, 0.5, 1.5], [2.0, 2.0, 0.5]];
    let names = ["a".to_string(), "b".to_string(), "c".to_string()];
    let matrix = scatter_matrix_svg(
        samples.view(),
        &names,
        None,
        None,
        &MatrixLayout {
            pairs: MatrixPairs::LowerTriangle,
            ..MatrixLayout::default()
        },
        &sized("Matrix"),
        &AxesOptions::default(),
    );
    assert_eq!(size_of(&texts(&matrix.unwrap().svg), "Matrix"), Some(13.0));

    let scene = Scene3d {
        lines: vec![Line3d {
            points: [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            color: designopt_plotting::style::BLUE,
            width: 1.5,
            pattern: LinePattern::Solid,
            opacity: 1.0,
            layer: LineLayer::Data,
        }],
        ..Scene3d::default()
    };
    let view = scene3d_svg(
        &scene,
        &Camera3d::default(),
        &sized("Scene"),
        &AxesOptions::default(),
    )
    .unwrap();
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
    let projection = projection_svg(
        &data,
        &ProjectionStyle::default(),
        &sized("Projection"),
        &AxesOptions::default(),
    );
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
    assert_eq!(title, 13.0, "the stage title takes the title size");
}

/// The default options draw the full-width size table: 10, 10, 11, 12, and 10 points.
#[test]
fn default_text_sizes_follow_the_size_table() {
    let options = FigureOptions {
        title: "Sizes".into(),
        ..FigureOptions::default()
    };
    let drawn = texts(&curves(options).svg);
    let points = |size: f64| size * 100.0 / 72.0;
    assert_categories(
        &drawn,
        [points(10.0), points(11.0), points(12.0), points(10.0)],
    );
}

/// The interpreter decides the markup: `Tex` writes "m^3" as a power, and `None` keeps it literal.
#[test]
fn literal_interpreter_keeps_carets_as_text() {
    let label = |interpreter: TextInterpreter| {
        let options = FigureOptions {
            interpreter,
            ..FigureOptions::default()
        };
        let options_axes = AxesOptions {
            y_label: "volume (m^3)".into(),
            ..AxesOptions::default()
        };
        history_svg(&[1.0, 2.0, 3.0], &options, &options_axes)
            .unwrap()
            .svg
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

/// An escaped dollar sign is literal and leaves the next mathematics span intact.
#[test]
fn escaped_dollar_sign_keeps_the_next_mathematics_span() {
    let options = FigureOptions {
        title: "Cost (\\$) and $x_{1}$".into(),
        ..FigureOptions::default()
    };
    let svg = history_svg(&[1.0, 2.0, 3.0], &options, &AxesOptions::default())
        .unwrap()
        .svg;
    assert!(svg.contains(
        "Cost ($) and <tspan font-style=\"italic\">x</tspan><tspan baseline-shift=\"sub\" font-size=\"85%\">1</tspan>"
    ));
}

/// A subscript group without its closing brace keeps its last character.
#[test]
fn unclosed_subscript_group_keeps_its_last_character() {
    let axes = AxesOptions {
        y_label: "$x_{abc$".into(),
        ..AxesOptions::default()
    };
    let svg = history_svg(&[1.0, 2.0, 3.0], &FigureOptions::default(), &axes)
        .unwrap()
        .svg;
    assert!(svg.contains("<tspan baseline-shift=\"sub\" font-size=\"85%\">abc</tspan>"));
}

/// Mathematics spans draw subscripts in every figure, and default names are italic with a subscript.
#[test]
fn mathematics_spans_draw_subscripts_in_axis_labels_legends_and_default_names() {
    let sub =
        |text: &str| format!("<tspan baseline-shift=\"sub\" font-size=\"85%\">{text}</tspan>");
    let italic = |text: &str| format!("<tspan font-style=\"italic\">{text}</tspan>");
    let series = Series2d {
        label: "$x_{r1}$".into(),
        points: vec![[0.0, 1.0], [1.0, 2.0]],
        color: designopt_plotting::style::BLUE,
        style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
        dashed: false,
    };
    let axes = AxesOptions {
        y_label: "$V_{after}/V_{ds}$".into(),
        ..AxesOptions::default()
    };
    let other = Series2d {
        label: "other".into(),
        ..series.clone()
    };
    let svg = diagnostic_svg(&[series, other], &[], &[], &FigureOptions::default(), &axes)
        .unwrap()
        .svg;
    assert!(svg.contains(&format!(
        "{}{}/{}{}",
        italic("V"),
        sub("after"),
        italic("V"),
        sub("ds")
    )));
    // Inside a span, a single letter is italic, also in a subscript.
    assert!(svg.contains(&format!(
        "{}{}",
        italic("x"),
        sub(&format!("{}1", italic("r")))
    )));
    // The objective progress view names unnamed design variables $x_{1}$ and $x_{2}$.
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
    let defaults = objective_progress_svg(
        &progress,
        None,
        &ObjectiveProgressOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap()
    .svg;
    assert!(defaults.contains(&format!("{}{}", italic("x"), sub("1"))));
    assert!(!defaults.contains("$"));
}

/// Physical sizes convert at 100 pixels per inch, and invalid sizes leave the figure size unchanged.
#[test]
fn physical_figure_sizes_convert_at_100_pixels_per_inch() {
    let vector = reference_vector("G197-figure-size-units.json");
    let mut checked = 0;
    for case in vector["cases"].as_array().expect("cases") {
        let name = case["units"].as_str().expect("units");
        let units = LengthUnit::from_name(name).expect("a shared unit name");
        assert_eq!(units.as_str(), name);
        let value = |key: &str, i: usize| case[key][i].as_f64().expect("number");
        let mut options = FigureOptions::default();
        options
            .set_figure_size([value("size", 0), value("size", 1)], units)
            .unwrap();
        let expected = |i: usize| (value("size_inches", i) * 100.0).round() as u32;
        assert_eq!(
            (options.width, options.height),
            (expected(0), expected(1)),
            "{name}"
        );
        checked += 1;
    }
    assert_eq!(checked, 5);
    for (size, units) in [
        ([2.0, 2.0], LengthUnit::Centimeters),
        ([0.0, 4.0], LengthUnit::Inches),
        ([f64::NAN, 4.0], LengthUnit::Inches),
        ([1e9, 4.0], LengthUnit::Inches),
    ] {
        let mut options = FigureOptions::default();
        let result = options.set_figure_size(size, units);
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{size:?}"
        );
        let unchanged = FigureOptions::default();
        assert_eq!(
            (options.width, options.height),
            (unchanged.width, unchanged.height)
        );
    }
}

/// An empty legend label gives no legend entry.
#[test]
fn empty_legend_labels_add_no_legend_entry() {
    // The distinct 13-pixel legend size identifies the legend entries; the notes, which also take
    // the legend size and hold a colon, and an empty count note are left out.
    let options = FigureOptions {
        legend_font_size: 13.0,
        ..FigureOptions::default()
    };
    let options_axes = AxesOptions::default();
    let legend = |svg: &str| -> Vec<String> {
        texts(svg)
            .into_iter()
            .filter(|item| item.size == Some(13.0) && !item.text.is_empty())
            .filter(|item| !item.text.contains(": "))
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
    let plot = scatter_svg_colored(
        points.view(),
        &[good, other, other],
        &categories,
        &options,
        &options_axes,
    )
    .unwrap();
    assert_eq!(legend(&plot.svg), vec!["good design (1)".to_string()]);
    assert_eq!(plot.plotted, 3);

    let scene = Scene3d {
        lines: vec![Line3d {
            points: [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            color: other,
            width: 1.5,
            pattern: LinePattern::Solid,
            opacity: 1.0,
            layer: LineLayer::Data,
        }],
        legend: vec![SceneLegendEntry {
            label: String::new(),
            color: other,
            symbol: SceneSymbol::Line,
            count: false,
        }],
        ..Scene3d::default()
    };
    let view = scene3d_svg(&scene, &Camera3d::default(), &options, &options_axes).unwrap();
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
        &projection_svg(&data, &ProjectionStyle::default(), &options, &options_axes)
            .unwrap()
            .svg,
    );
    let without = legend(
        &projection_svg(&data, &unlabeled, &options, &options_axes)
            .unwrap()
            .svg,
    );
    assert_eq!(without.len() + 1, labeled.len());
    assert!(without.iter().all(|text| !text.starts_with(" (")));
}

/// Zero, negative, NaN, and infinite text sizes are input errors.
#[test]
fn invalid_text_sizes_are_rejected() {
    let fields: [fn(&mut FigureOptions) -> &mut f64; 5] = [
        |o| &mut o.text_font_size,
        |o| &mut o.axes_font_size,
        |o| &mut o.label_font_size,
        |o| &mut o.title_font_size,
        |o| &mut o.legend_font_size,
    ];
    for field in fields {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut options = FigureOptions::default();
            *field(&mut options) = value;
            assert!(
                matches!(options.validate(), Err(DesignOptError::InvalidInput(message)) if message == "font sizes must be finite and positive"),
                "{value}"
            );
        }
    }
}

/// Histogram captions of a scatter matrix fit above their data areas and keep one top per row.
#[test]
fn histogram_captions_fit_above_the_data_area() {
    let samples = array![[0.0, 1.0], [1.0, 0.5], [2.0, 2.0], [0.5, 1.5]];
    let names = ["a".to_string(), "b".to_string()];
    for label in [16.0, 48.0] {
        let options = FigureOptions {
            width: 1200,
            height: 900,
            label_font_size: label,
            ..FigureOptions::default()
        };
        let options_axes = AxesOptions::default();
        let svg = scatter_matrix_svg(
            samples.view(),
            &names,
            None,
            None,
            &MatrixLayout::default(),
            &options,
            &options_axes,
        )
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
            // A caption's descenders reach a quarter of its size below the baseline.
            assert!(baseline >= size, "{name}: baseline {baseline}, size {size}");
            assert!(
                baseline + 0.25 * size <= data_top,
                "{name}: data top {data_top}"
            );
            assert_eq!(data_top, panels[row].0, "{name}: data top of the row");
        }
    }
}

/// The count axis of a matrix histogram follows the axis text sizes.
#[test]
fn histogram_count_axis_follows_the_axis_text_sizes() {
    // Each value 0 to 9 occurs four times per variable, so the largest bin count is above 5.
    let samples = Array2::from_shape_fn((40, 2), |(r, c)| ((r * 7 + c * 3) % 10) as f64);
    let names = ["a".to_string(), "b".to_string()];
    // Count numbers are 12/14 of the tick-label size, and the name "count" 12/16 of the label size.
    for (axes, label, expected) in [(14.0, 16.0, 12.0), (28.0, 32.0, 24.0)] {
        let options = FigureOptions {
            axes_font_size: axes,
            label_font_size: label,
            ..FigureOptions::default()
        };
        let options_axes = AxesOptions::default();
        let svg = scatter_matrix_svg(
            samples.view(),
            &names,
            None,
            None,
            &MatrixLayout::default(),
            &options,
            &options_axes,
        )
        .unwrap()
        .svg;
        for (_, histogram) in &matrix_panels(&svg)[2..] {
            let muted: Vec<(f64, &str)> = histogram
                .split("<text ")
                .skip(1)
                .filter(|text| text.contains("fill=\"#444444\""))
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

/// Matrix box and count notes wider than the figure wrap at a large legend size.
#[test]
fn matrix_notes_wrap_at_a_large_legend_size() {
    // The nonfinite sample makes the count note appear.
    let samples = array![[0.0, 1.0], [1.0, 0.5], [2.0, 2.0], [0.5, f64::NAN]];
    let names = ["a".to_string(), "b".to_string()];
    let figure = FigureOptions {
        legend_font_size: 18.0,
        ..FigureOptions::default()
    };
    let svg = scatter_matrix_svg(
        samples.view(),
        &names,
        None,
        Some((&[0.5, 0.5], &[1.5, 1.5])),
        &MatrixLayout::default(),
        &figure,
        &AxesOptions::default(),
    )
    .unwrap()
    .svg;
    let drawn = texts(&svg);
    let line = |start: &str| {
        drawn
            .iter()
            .position(|item| item.text.starts_with(start))
            .expect(start)
    };
    let first = line("4 samples, 2 scatter panels and 2 histograms;");
    assert!(
        !drawn[first].text.contains("nonfinite"),
        "{:?}",
        drawn[first]
    );
    assert!(line("with a nonfinite value: 1") > first);
    let box_note = line("a box projection also contains");
    assert!(
        !drawn[box_note].text.ends_with("variable"),
        "{:?}",
        drawn[box_note]
    );
    assert_eq!(drawn[box_note].size, Some(18.0));
    assert!(drawn[box_note + 1].text.ends_with("variable"));
}

/// Text sizes that cannot fit give an input error before any SVG is written.
#[test]
fn text_sizes_that_cannot_fit_are_input_errors() {
    let samples = array![[0.0, 1.0], [1.0, 0.5]];
    let names = ["a".to_string(), "b".to_string()];
    let matrix = scatter_matrix_svg(
        samples.view(),
        &names,
        None,
        None,
        &MatrixLayout::default(),
        &FigureOptions {
            legend_font_size: 1e10,
            ..FigureOptions::default()
        },
        &AxesOptions::default(),
    );
    assert!(
        matches!(&matrix, Err(DesignOptError::InvalidInput(m)) if m == "scatter matrix exceeds 32768 pixels per side"),
        "{matrix:?}"
    );

    let huge_title = FigureOptions {
        title: "Title".into(),
        title_font_size: 1e300,
        ..FigureOptions::default()
    };
    let (lower, upper) = (
        array![[0.0, 1.0], [0.5, 1.5]],
        array![[2.0, 3.0], [1.5, 2.5]],
    );
    let boxes = box_history_svg(
        lower.view(),
        upper.view(),
        &names,
        None,
        None,
        None,
        &huge_title,
    );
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
        let options = FigureOptions {
            axes_font_size: axes,
            ..FigureOptions::default()
        };
        let options_axes = AxesOptions::default();
        let projection =
            projection_svg(&data, &ProjectionStyle::default(), &options, &options_axes);
        assert!(
            matches!(&projection, Err(DesignOptError::InvalidInput(m)) if m.starts_with("figure is too small for its text sizes")),
            "{axes}: {projection:?}"
        );
    }
}

/// Return the left edge of the data clip rectangle of each nested panel.
fn panel_data_lefts(svg: &str) -> Vec<f64> {
    svg.split("<svg x=\"")
        .skip(1)
        .map(|panel| {
            let clip = &panel[panel.find("-data\"><rect ").expect("a data clip")..];
            number_after(clip, "<rect", "x")
        })
        .collect()
}

/// The text options of a projection style replace the plot option sizes, which apply without them.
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
    let options = FigureOptions {
        label_font_size: 32.0,
        legend_font_size: 20.0,
        ..FigureOptions::default()
    };
    let options_axes = AxesOptions::default();
    // Axis labels take the label size; style sizes are points at 100/72 pixels per point.
    let plain = texts(
        &projection_svg(&data, &labeled, &options, &options_axes)
            .unwrap()
            .svg,
    );
    assert_eq!(size_of(&plain, "first"), Some(32.0));
    assert_eq!(size_of(&plain, "second"), Some(32.0));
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
    let drawn = texts(
        &projection_svg(&data, &styled, &options, &options_axes)
            .unwrap()
            .svg,
    );
    assert_eq!(size_of(&drawn, "first"), Some(25.0));
    assert_eq!(size_of(&drawn, "second"), Some(25.0));
    assert_eq!(size_of(&drawn, "valid design (2)"), Some(16.67));
}

/// The Bayesian history view draws the text sizes of its figure options.
#[test]
fn bayesian_history_text_follows_the_size_options() {
    use designopt_plotting::{
        BayesianFigureOptions, BayesianHistory, BayesianHistoryRecord, bayesian_history_svg,
    };
    let history = BayesianHistory {
        initial_objective_value: Some(0.8),
        // The nonfinite objective value makes the count note appear.
        records: vec![
            BayesianHistoryRecord {
                iteration: 1,
                objective_value: 0.5,
                predicted_improvement: vec![0.3, 0.2],
                acquisition_kind: designopt_plotting::BayesianScoreKind::Acquisition,
            },
            BayesianHistoryRecord {
                iteration: 2,
                objective_value: f64::NAN,
                predicted_improvement: vec![0.3, 0.2],
                acquisition_kind: designopt_plotting::BayesianScoreKind::Acquisition,
            },
        ],
        n_iterations: 2,
    };
    let options = BayesianFigureOptions {
        include_legend: false,
    };
    // The panel title takes the label size, as the axis labels do.
    let title = "largest acquisition value of the candidates of each iteration, before evaluation";
    let default = FigureOptions::default();
    for (plot, [title_size, label_size, note_size]) in [
        (
            default.clone(),
            [
                default.label_font_size,
                default.label_font_size,
                default.legend_font_size,
            ],
        ),
        (
            FigureOptions {
                legend_font_size: 22.0,
                label_font_size: 20.0,
                ..FigureOptions::default()
            },
            [20.0, 20.0, 22.0],
        ),
    ] {
        let drawn = texts(&bayesian_history_svg(&history, &options, &plot).unwrap().svg);
        assert_eq!(size_of(&drawn, title), Some(title_size));
        assert_eq!(size_of(&drawn, "incumbent objective"), Some(label_size));
        let note = drawn
            .iter()
            .find(|item| item.text.starts_with("incumbents shown: "))
            .expect("count note");
        assert_eq!(note.size, Some(note_size));
    }
}

/// The scale note of the progress views follows the general text size and the zoom caption the
/// legend size.
#[test]
fn progress_notes_follow_their_text_sizes() {
    use designopt_plotting::{
        ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, PopulationFrame,
        PopulationProgressData, PopulationProgressOptions, constraint_progress_svg,
        population_progress_svg,
    };
    // The violations draw a symmetric logarithmic axis; the 4 % population window zooms.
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
    // The scale note is 11/12 of the general text size; the zoom caption is a note at the legend
    // size.
    for ([text_font_size, legend_font_size], [scale_size, caption_size]) in
        [([12.0, 14.0], [11.0, 14.0]), ([24.0, 20.0], [22.0, 20.0])]
    {
        let plot = FigureOptions {
            text_font_size,
            legend_font_size,
            ..FigureOptions::default()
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

/// The stacked panels of a per-variable summary set their common left margin from the text sizes.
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
    let lefts = |plot: &FigureOptions| {
        let figures = design_variable_summaries_svg(
            &history,
            &DesignVariableSummaryPlotOptions::default(),
            plot,
        )
        .unwrap();
        panel_data_lefts(&figures[0].svg)
    };
    let standard = lefts(&FigureOptions::default());
    let large = lefts(&FigureOptions {
        axes_font_size: 28.0,
        label_font_size: 24.0,
        ..FigureOptions::default()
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

/// Truss member numbers without their own size take the general text size, in 2D and 3D.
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
            let plot = FigureOptions {
                text_font_size,
                ..FigureOptions::default()
            };
            let drawn = texts(
                &truss_structure_svg(&data, &style, &plot, &AxesOptions::default())
                    .unwrap()
                    .svg,
            );
            assert_eq!(
                size_of(&drawn, "1"),
                Some(expected),
                "{} coordinates",
                nodes.ncols()
            );
        }
    }
}

/// The color key of the scalarized projection panels follows the text interpreter.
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
        let options = FigureOptions {
            interpreter,
            ..FigureOptions::default()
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
