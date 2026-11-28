//! Truss structure figures draw the requested trusses, wall, loads, supports, and legend, and
//! reject invalid inputs before drawing. No windows are created.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::*;
use ndarray::{Array2, Array3, array};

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

/// The 4-bar planar truss: one movable node (node 1), pinned at nodes 0 and 3, loaded at node 1.
struct FourBar {
    nodes: Array2<f64>,
    prescribed: Array2<f64>,
    forces: Array2<f64>,
    members: [[usize; 2]; 4],
}

impl FourBar {
    /// Return the fixture of the specification; the load acts on the movable node, so the drawn
    /// geometries can be told apart.
    fn new() -> Self {
        let free = f64::NAN;
        Self {
            nodes: array![[0.0, 0.0], [free, free], [1.0, 1.0], [0.0, 1.0]],
            prescribed: array![[0.0, 0.0], [free, free], [free, free], [0.0, 0.0]],
            forces: array![[0.0, 0.0], [0.0, -60000.0], [0.0, 0.0], [0.0, 0.0]],
            members: [[0, 1], [1, 2], [2, 3], [1, 3]],
        }
    }

    /// Return the structure data with the supports and the load, without designs.
    fn data(&self) -> TrussStructureData<'_> {
        TrussStructureData {
            node_forces: Some(self.forces.view()),
            prescribed_displacements: Some(self.prescribed.view()),
            ..TrussStructureData::new(self.nodes.view(), &self.members)
        }
    }
}

/// The 12-bar spatial truss: three movable nodes, pinned at nodes 0 to 2, loaded at node 6.
struct TwelveBar {
    nodes: Array2<f64>,
    prescribed: Array2<f64>,
    forces: Array2<f64>,
    members: [[usize; 2]; 12],
}

impl TwelveBar {
    /// Return the fixture of the specification.
    fn new() -> Self {
        let free = f64::NAN;
        let mut prescribed = Array2::from_elem((7, 3), free);
        prescribed
            .slice_axis_mut(ndarray::Axis(0), ndarray::Slice::from(0..3))
            .fill(0.0);
        let mut forces = Array2::zeros((7, 3));
        forces[[6, 2]] = -60000.0;
        Self {
            nodes: array![
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 1.0],
                [0.0, 1.0, 0.0],
                [free, free, free],
                [free, free, free],
                [free, free, free],
                [2.0, 0.5, 0.5]
            ],
            prescribed,
            forces,
            members: [
                [0, 3],
                [1, 4],
                [2, 5],
                [0, 4],
                [2, 3],
                [2, 4],
                [3, 4],
                [4, 5],
                [3, 5],
                [3, 6],
                [4, 6],
                [5, 6],
            ],
        }
    }
}

/// The legend names every drawn group in the documented order, and the counts describe the
/// displayed members.
///
/// Fixture: the 4-bar truss with the initial design `[1, 0.5]`, the optimized design `[1.5, 0.8]`
/// with zero displacements except node 2 at `(0, -0.004)`, one sample design `[1.2, 0.6]`, and
/// `show_legend`. Expected: the legend texts of DesignOptPy plus "sampled trusses (1)", with "×"
/// and the scale 25; 4 members × 3 displayed trusses = 12 plotted; the count note; the initial
/// truss in the darkened light grey `#969696` (`PHASE_COLOR` through the light-color rule) and the
/// sample in the darkened cyan `#52a3be`. Regression: missing layers, a wrong magnification text,
/// legend groups in another order, or light strokes drawn without the light-color rule.
#[test]
fn structure_figure_names_drawn_layers_in_the_legend() {
    let truss = FourBar::new();
    let mut motion = Array2::zeros((4, 2));
    motion[[2, 1]] = -0.004;
    let samples = array![[1.2, 0.6]];
    let data = TrussStructureData {
        initial_design: Some(&[1.0, 0.5]),
        optimized_design: Some(&[1.5, 0.8]),
        optimized_displacements: Some(motion.view()),
        sample_designs: Some(samples.view()),
        ..truss.data()
    };
    let style = TrussStructureOptions {
        show_legend: true,
        ..TrussStructureOptions::default()
    };
    let plot = truss_structure_svg(&data, &style, &PlotOptions::default()).unwrap();
    check_xml(&plot);
    let expected = [
        "initial truss",
        "optimized truss",
        "optimized truss, deformed, displacement × 25",
        "sampled trusses (1)",
        "support wall",
        "applied load",
    ];
    let texts = texts(&plot);
    let legend: Vec<&str> = texts
        .iter()
        .map(String::as_str)
        .filter(|text| {
            text.contains("truss") && !text.starts_with("trusses shown")
                || ["support wall", "applied load"].contains(text)
        })
        .collect();
    assert_eq!(legend, expected);
    assert_eq!((plot.plotted, plot.skipped), (12, 0));
    assert!(
        texts
            .iter()
            .any(|text| text == "trusses shown: 3; members per truss: 4")
    );
    assert!(plot.svg.contains("stroke=\"#969696\""));
    assert!(plot.svg.contains("stroke=\"#52a3be\""));
}

/// Each switch adds or removes its group: wall, loads, axes, legend, and supports.
///
/// Fixture: the 4-bar truss with the initial design. With `show_wall: false`, `show_loads: false`,
/// and `show_axes: true`, the figure has no 11-pixel wall line, no 1.7-pixel arrow shaft, and the
/// axis tick paths; adding `show_supports` and `show_legend` draws two filled support triangles
/// and the key "pinned support". The defaults draw the wall and the arrow and hide the axes.
/// Regression: switches that do not act.
#[test]
fn structure_switches_remove_wall_loads_axes_and_legend() {
    let truss = FourBar::new();
    let data = TrussStructureData {
        initial_design: Some(&[1.0, 0.5]),
        ..truss.data()
    };
    let wall = "stroke-width=\"11\"";
    let shaft = "stroke-width=\"1.7\"";
    let axis = "stroke=\"#444444\" stroke-width=\"1\" fill=\"none\"";
    let bare = TrussStructureOptions {
        show_wall: false,
        show_loads: false,
        show_axes: true,
        ..TrussStructureOptions::default()
    };
    let plot = truss_structure_svg(&data, &bare, &PlotOptions::default()).unwrap();
    check_xml(&plot);
    assert!(!plot.svg.contains(wall));
    assert!(!plot.svg.contains(shaft));
    assert!(plot.svg.contains(axis));
    assert!(!texts(&plot).iter().any(|text| text == "initial truss"));
    let supported = TrussStructureOptions {
        show_supports: true,
        show_legend: true,
        ..bare
    };
    let plot = truss_structure_svg(&data, &supported, &PlotOptions::default()).unwrap();
    check_xml(&plot);
    let pinned = "fill=\"#444444\" stroke=\"#444444\" stroke-width=\"1.4\"";
    // Two triangles at the supports and one in the legend key.
    assert_eq!(plot.svg.matches(pinned).count(), 3);
    let texts = texts(&plot);
    assert!(texts.iter().any(|text| text == "pinned support"));
    assert!(!texts.iter().any(|text| text == "roller support"));
    let plot = truss_structure_svg(
        &data,
        &TrussStructureOptions::default(),
        &PlotOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    assert_eq!(plot.svg.matches(wall).count(), 1);
    assert_eq!(plot.svg.matches(shaft).count(), 1);
    assert!(!plot.svg.contains(axis));
}

/// A three-column truss is a scene with the wall rectangle and a 3D arrow of one shaft and two
/// head segments.
///
/// Fixture: the 12-bar truss with the initial design `[1, 0, 0, 1, 0.5, 1, 1, 1, 0]` and the
/// default style. Expected: one translucent wall group with two faces, three 1.7-pixel arrow
/// segments, 12 plotted members, and the count note. Regression: 3D path failures.
#[test]
fn three_dimensional_structure_draws_wall_and_arrow_heads() {
    let truss = TwelveBar::new();
    let data = TrussStructureData {
        node_forces: Some(truss.forces.view()),
        prescribed_displacements: Some(truss.prescribed.view()),
        initial_design: Some(&[1.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.0]),
        ..TrussStructureData::new(truss.nodes.view(), &truss.members)
    };
    let plot = truss_structure_svg(
        &data,
        &TrussStructureOptions::default(),
        &PlotOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    // One translucent wall group: the group carries the shared 0.4-pixel seam, each of its two
    // faces only its shaded color.
    assert_eq!(plot.svg.matches("<g opacity=\"0.400\" ").count(), 1);
    assert_eq!(plot.svg.matches("stroke-width=\"0.4\"").count(), 1);
    assert_eq!(plot.svg.matches("<path color=\"").count(), 2);
    assert_eq!(plot.svg.matches("stroke-width=\"1.7\"").count(), 3);
    assert_eq!((plot.plotted, plot.skipped), (12, 0));
    assert!(
        texts(&plot)
            .iter()
            .any(|text| text == "trusses shown: 1; members per truss: 12")
    );
}

/// Each truss of a 3D scene writes its member numbers in its own text style.
///
/// Fixture: a two-node spatial truss, node 0 at the origin and node 1 movable along x, with the
/// initial design `[1]` and the optimized design `[-1]`, so the two member numbers lie apart.
/// The initial numbers are 10-pixel purple text without a chip; the optimized numbers are
/// 20-pixel blue text on a chip. Wall and loads are off. Expected: one 10-pixel purple "1", one
/// 20-pixel blue "1", and exactly one chip. Regression: every truss of a scene drawn with the
/// member-number style of the last truss that shows numbers.
#[test]
fn three_dimensional_member_numbers_keep_each_truss_style() {
    let nodes = array![[0.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0]];
    let data = TrussStructureData {
        initial_design: Some(&[1.0]),
        optimized_design: Some(&[-1.0]),
        ..TrussStructureData::new(nodes.view(), &[[0, 1]])
    };
    let mut style = TrussStructureOptions {
        show_wall: false,
        show_loads: false,
        ..TrussStructureOptions::default()
    };
    style.initial_options.show_bar_numbers = true;
    style.initial_options.bar_number_options = TrussTextStyle {
        fontsize: Some(10.0),
        color: Some(designopt_plotting::style::PURPLE),
        bbox: false,
    };
    style.optimized_options.show_bar_numbers = true;
    style.optimized_options.bar_number_options = TrussTextStyle {
        fontsize: Some(20.0),
        color: Some(designopt_plotting::style::BLUE),
        bbox: true,
    };
    let plot = truss_structure_svg(&data, &style, &PlotOptions::default()).unwrap();
    check_xml(&plot);
    assert_eq!(
        plot.svg
            .matches("font-size=\"10\" fill=\"#aa3377\">1</text>")
            .count(),
        1
    );
    assert_eq!(
        plot.svg
            .matches("font-size=\"20\" fill=\"#4477aa\">1</text>")
            .count(),
        1
    );
    assert_eq!(plot.svg.matches("fill-opacity=\"0.92\"").count(), 1);
}

/// Style fields that the drawing does not use add no input error; used fields stay checked.
///
/// Fixture: the 4-bar truss with the initial design and without displacements or member
/// numbers. A zero `deformed_options.linewidth` and a zero `bar_number_options.fontsize` of the
/// initial truss are accepted, as in DesignOptPy. With initial displacements (so the deformed
/// layer is drawn) the zero width is an input error, and with `show_bar_numbers` the zero font
/// size is an input error. Regression: unused style inputs that reject a drawable truss.
#[test]
fn unused_style_inputs_add_no_input_error() {
    let truss = FourBar::new();
    let motion = Array2::zeros((4, 2));
    let data = TrussStructureData {
        initial_design: Some(&[1.0, 0.5]),
        ..truss.data()
    };
    let mut unused = TrussStructureOptions::default();
    unused.initial_options.deformed_options.linewidth = Some(0.0);
    unused.initial_options.bar_number_options.fontsize = Some(0.0);
    let plot = truss_structure_svg(&data, &unused, &PlotOptions::default()).unwrap();
    check_xml(&plot);
    let displaced = TrussStructureData {
        initial_displacements: Some(motion.view()),
        ..data
    };
    assert!(matches!(
        truss_structure_svg(&displaced, &unused, &PlotOptions::default()),
        Err(DesignOptError::InvalidInput(message)) if message.contains("line width")
    ));
    let mut numbered = unused.clone();
    numbered.initial_options.show_bar_numbers = true;
    assert!(matches!(
        truss_structure_svg(&data, &numbered, &PlotOptions::default()),
        Err(DesignOptError::InvalidInput(message)) if message.contains("font size")
    ));
}

/// Every invalid input is an input error before drawing.
///
/// Fixture: the 4-bar truss with the initial design, changed one input at a time: a three-value
/// design; optimized displacements without an optimized design; no truss to draw; a camera for a
/// two-column truss; a logarithmic axis; an invalid style width; sample colors without samples; a
/// negative wall margin; a zero load length; nonfinite displacements; one area too few; a small
/// `max_points`; and a two-node truss whose nodes coincide at its optimized design, so the default
/// arrow length is zero. Regression: unchecked inputs, partial figures, or invalid SVG.
#[test]
fn structure_inputs_are_checked_before_drawing() {
    let truss = FourBar::new();
    let initial = [1.0, 0.5];
    let valid = TrussStructureData {
        initial_design: Some(&initial),
        ..truss.data()
    };
    let style = TrussStructureOptions::default();
    let options = PlotOptions::default();
    assert!(truss_structure_svg(&valid, &style, &options).is_ok());
    let rejected =
        |data: &TrussStructureData<'_>, style: &TrussStructureOptions, options: &PlotOptions| {
            matches!(
                truss_structure_svg(data, style, options),
                Err(DesignOptError::InvalidInput(_))
            )
        };
    let zero_motion = Array2::zeros((4, 2));
    let nonfinite_motion = Array2::from_elem((4, 2), f64::NAN);
    let data_cases = [
        TrussStructureData {
            initial_design: Some(&[1.0, 0.5, 0.2]),
            ..valid
        },
        TrussStructureData {
            optimized_displacements: Some(zero_motion.view()),
            ..valid
        },
        TrussStructureData {
            initial_design: None,
            ..valid
        },
        TrussStructureData {
            initial_displacements: Some(nonfinite_motion.view()),
            ..valid
        },
        TrussStructureData {
            cross_section_areas: Some(&[1.0, 2.0, 3.0]),
            ..valid
        },
    ];
    for data in &data_cases {
        assert!(rejected(data, &style, &options));
    }
    let mut thin = TrussStructureOptions::default();
    thin.initial_options.truss_options.linewidth = Some(0.0);
    let style_cases = [
        TrussStructureOptions {
            camera: Some(Camera3d::default()),
            ..style.clone()
        },
        thin,
        TrussStructureOptions {
            sample_colors: vec![[0, 0, 0]],
            ..style.clone()
        },
        TrussStructureOptions {
            wall_margin_fraction: Some(-0.1),
            ..style.clone()
        },
        TrussStructureOptions {
            load_length: Some(0.0),
            ..style.clone()
        },
    ];
    for style in &style_cases {
        assert!(rejected(&valid, style, &options));
    }
    for options in [
        PlotOptions {
            x_scale: AxisScale::Log,
            ..PlotOptions::default()
        },
        PlotOptions {
            max_points: 3,
            ..PlotOptions::default()
        },
    ] {
        assert!(rejected(&valid, &style, &options));
    }
    let nodes = array![[0.0, 0.0], [f64::NAN, f64::NAN]];
    let prescribed = array![[0.0, 0.0], [f64::NAN, f64::NAN]];
    let forces = array![[0.0, 0.0], [0.0, -1.0]];
    let collapsed = TrussStructureData {
        node_forces: Some(forces.view()),
        prescribed_displacements: Some(prescribed.view()),
        optimized_design: Some(&[0.0, 0.0]),
        ..TrussStructureData::new(nodes.view(), &[[0, 1]])
    };
    assert!(rejected(&collapsed, &style, &options));
    // Without loads the same geometry is drawn; the wall falls back to a unit range.
    let unloaded = TrussStructureOptions {
        show_loads: false,
        ..style.clone()
    };
    assert!(truss_structure_svg(&collapsed, &unloaded, &options).is_ok());
    let empty = Array3::<f64>::zeros((0, 4, 2));
    assert!(rejected(
        &TrussStructureData {
            sample_displacements: Some(empty.view()),
            ..valid
        },
        &style,
        &options
    ));
}
