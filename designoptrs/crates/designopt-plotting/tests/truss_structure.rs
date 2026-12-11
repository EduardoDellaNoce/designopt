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
    /// Return the specification fixture, loaded at the movable node so the drawn geometries differ.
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

/// The legend names every drawn group in order, and the counts describe the displayed members.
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
    let plot = truss_structure_svg(
        &data,
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    let expected = [
        "initial truss",
        "optimized truss",
        "optimized truss, deformed, displacement × 25",
        "sampled truss",
        "support wall",
        "applied load",
    ];
    let texts = texts(&plot);
    let legend: Vec<&str> = texts
        .iter()
        .map(String::as_str)
        .filter(|text| text.contains("truss") || ["support wall", "applied load"].contains(text))
        .collect();
    assert_eq!(legend, expected);
    // 4 members times 3 displayed trusses.
    assert_eq!((plot.plotted, plot.skipped), (12, 0));
    // The light initial grey and the sample cyan are darkened by the light-color rule.
    assert!(plot.svg.contains("stroke=\"#969696\""));
    assert!(plot.svg.contains("stroke=\"#52a3be\""));
}

/// Each switch adds or removes its group: wall, loads, axes, legend, and supports.
#[test]
fn structure_switches_remove_wall_loads_axes_and_legend() {
    let truss = FourBar::new();
    let data = TrussStructureData {
        initial_design: Some(&[1.0, 0.5]),
        ..truss.data()
    };
    let wall = "stroke-width=\"11\"";
    let shaft = "stroke-width=\"1.7\"";
    // The axis spines are 0.8 points wide (1.11 pixels).
    let axis = "stroke=\"#000000\" stroke-width=\"1.11\" fill=\"none\"";
    let bare = TrussStructureOptions {
        show_wall: false,
        show_loads: false,
        show_axes: true,
        ..TrussStructureOptions::default()
    };
    let plot = truss_structure_svg(
        &data,
        &bare,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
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
    let plot = truss_structure_svg(
        &data,
        &supported,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    let pinned = "fill=\"#bbbbbb\" stroke=\"#444444\" stroke-width=\"1.4\"";
    // Two triangles at the supports and one in the legend key.
    assert_eq!(plot.svg.matches(pinned).count(), 3);
    let texts = texts(&plot);
    assert!(texts.iter().any(|text| text == "pinned support"));
    assert!(!texts.iter().any(|text| text == "roller support"));
    let plot = truss_structure_svg(
        &data,
        &TrussStructureOptions::default(),
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    assert_eq!(plot.svg.matches(wall).count(), 1);
    assert_eq!(plot.svg.matches(shaft).count(), 1);
    assert!(!plot.svg.contains(axis));
}

/// A three-column truss draws a scene with the wall rectangle and a 3D load arrow.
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
        &FigureOptions::default(),
        &AxesOptions::default(),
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
}

/// Each truss of a 3D scene writes its member numbers in its own text style.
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
    let plot = truss_structure_svg(
        &data,
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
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

/// Unused style fields add no input error, and used fields stay checked.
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
    let plot = truss_structure_svg(
        &data,
        &unused,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    check_xml(&plot);
    let displaced = TrussStructureData {
        initial_displacements: Some(motion.view()),
        ..data
    };
    assert!(matches!(
        truss_structure_svg(&displaced, &unused, &FigureOptions::default(), &AxesOptions::default()),
        Err(DesignOptError::InvalidInput(message)) if message.contains("line width")
    ));
    let mut numbered = unused.clone();
    numbered.initial_options.show_bar_numbers = true;
    assert!(matches!(
        truss_structure_svg(&data, &numbered, &FigureOptions::default(), &AxesOptions::default()),
        Err(DesignOptError::InvalidInput(message)) if message.contains("font size")
    ));
}

/// Every invalid input is an input error before drawing.
#[test]
fn structure_inputs_are_checked_before_drawing() {
    let truss = FourBar::new();
    let initial = [1.0, 0.5];
    let valid = TrussStructureData {
        initial_design: Some(&initial),
        ..truss.data()
    };
    let style = TrussStructureOptions::default();
    let options = FigureOptions::default();
    let linear = AxesOptions::default();
    assert!(truss_structure_svg(&valid, &style, &options, &linear).is_ok());
    let rejected = |data: &TrussStructureData<'_>,
                    style: &TrussStructureOptions,
                    figure: &FigureOptions,
                    axes: &AxesOptions| {
        matches!(
            truss_structure_svg(data, style, figure, axes),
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
        assert!(rejected(data, &style, &options, &linear));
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
        assert!(rejected(&valid, style, &options, &linear));
    }
    for (figure, axes) in [
        (
            FigureOptions::default(),
            AxesOptions {
                x_scale: AxisScale::Log,
                ..AxesOptions::default()
            },
        ),
        (
            FigureOptions {
                max_points: 3,
                ..FigureOptions::default()
            },
            AxesOptions::default(),
        ),
    ] {
        assert!(rejected(&valid, &style, &figure, &axes));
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
    assert!(rejected(&collapsed, &style, &options, &linear));
    // Without loads the same geometry is drawn; the wall falls back to a unit range.
    let unloaded = TrussStructureOptions {
        show_loads: false,
        ..style.clone()
    };
    assert!(truss_structure_svg(&collapsed, &unloaded, &options, &linear).is_ok());
    let empty = Array3::<f64>::zeros((0, 4, 2));
    assert!(rejected(
        &TrussStructureData {
            sample_displacements: Some(empty.view()),
            ..valid
        },
        &style,
        &options,
        &linear
    ));
}

/// The overlap label of coincident nodes at the top right corner is drawn whole, inside the figure.
#[test]
fn overlap_label_at_the_corner_of_the_truss_is_not_cut() {
    let free = f64::NAN;
    let nodes = array![[0.0, 0.0], [free, free], [free, free], [0.0, 1.0]];
    let prescribed = array![[0.0, 0.0], [free, free], [free, free], [0.0, 0.0]];
    let members = [[0, 1], [1, 3], [0, 2], [2, 3], [0, 3]];
    let data = TrussStructureData {
        prescribed_displacements: Some(prescribed.view()),
        initial_design: Some(&[1.0, 0.7, 1.0, 1.0]),
        optimized_design: Some(&[1.0, 1.0, 1.0, 1.0 - 1e-6]),
        ..TrussStructureData::new(nodes.view(), &members)
    };
    let style = TrussStructureOptions {
        show_wall: false,
        show_node_movement: true,
        ..TrussStructureOptions::default()
    };
    let plot = truss_structure_svg(
        &data,
        &style,
        &FigureOptions::default(),
        &AxesOptions::default(),
    )
    .unwrap();
    // Walk the SVG: the figure size, the rectangle of each clip path, and the label with the
    // clip path of its innermost clipped group.
    let attribute = |element: &quick_xml::events::BytesStart<'_>, name: &str| -> Option<String> {
        element
            .attributes()
            .flatten()
            .find(|a| a.key.as_ref() == name.as_bytes())
            .map(|a| String::from_utf8_lossy(&a.value).into_owned())
    };
    let number = |text: Option<String>| -> f64 { text.unwrap().parse().unwrap() };
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    let (mut width, mut height) = (0.0, 0.0);
    let mut clips: Vec<(String, [f64; 4])> = Vec::new();
    let mut clip_id: Option<String> = None;
    let mut groups: Vec<Option<String>> = Vec::new();
    let mut text: Option<([f64; 3], Option<String>)> = None;
    let mut label: Option<([f64; 3], Option<String>)> = None;
    loop {
        match reader.read_event().unwrap() {
            quick_xml::events::Event::Start(element) => match element.name().as_ref() {
                b"svg" => {
                    width = number(attribute(&element, "width"));
                    height = number(attribute(&element, "height"));
                }
                b"clipPath" => clip_id = attribute(&element, "id"),
                b"g" => groups.push(
                    attribute(&element, "clip-path")
                        .map(|url| url.trim_start_matches("url(#").trim_end_matches(')').into()),
                ),
                b"text" => {
                    let place =
                        ["x", "y", "font-size"].map(|name| number(attribute(&element, name)));
                    text = Some((place, groups.iter().rev().flatten().next().cloned()));
                }
                _ => {}
            },
            quick_xml::events::Event::Empty(element) if element.name().as_ref() == b"rect" => {
                if let Some(id) = clip_id.take() {
                    let [x, y, w, h] =
                        ["x", "y", "width", "height"].map(|name| number(attribute(&element, name)));
                    clips.push((id, [x, y, x + w, y + h]));
                }
            }
            quick_xml::events::Event::Text(content)
                if String::from_utf8_lossy(content.as_ref()) == "2 node markers overlap" =>
            {
                label = text.clone();
            }
            quick_xml::events::Event::End(element) if element.name().as_ref() == b"g" => {
                groups.pop();
            }
            quick_xml::events::Event::Eof => break,
            _ => {}
        }
    }
    let ([x, y, size], clip) = label.expect("the overlap label is drawn");
    // A text box that holds the label: half a font size above the baseline center (0.35 font
    // sizes above the baseline), and at most 0.6 font sizes per character on each side of the
    // centered text.
    let half = 0.3 * size * "2 node markers overlap".len() as f64;
    let text_box = [x - half, y - 0.85 * size, x + half, y + 0.15 * size];
    let visible = match clip {
        Some(id) => {
            clips
                .iter()
                .find(|(name, _)| *name == id)
                .expect("clip path")
                .1
        }
        None => [0.0, 0.0, width, height],
    };
    assert!(
        text_box[0] >= visible[0]
            && text_box[1] >= visible[1]
            && text_box[2] <= visible[2]
            && text_box[3] <= visible[3],
        "label box {text_box:?} outside the visible area {visible:?}"
    );
}
