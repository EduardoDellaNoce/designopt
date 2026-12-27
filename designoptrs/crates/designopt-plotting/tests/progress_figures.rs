//! Behavior of the optimization progress views: frames, revealed records, markers, and counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, DesignOptError,
    FieldLimits, FigureOptions, GradientProgressData, GradientProgressOptions, GradientStep,
    HistoryRenderer, LandscapeGrid, LineSearchTrace, LineSearchTrial, ObjectiveProgressData,
    ObjectiveProgressOptions, POPULATION_MATRIX_VARIABLES, PopulationFrame, PopulationProgressData,
    PopulationProgressOptions, SvgPlot, WolfeTrace, WolfeTrial, constraint_progress_svg,
    design_limits, gradient_progress_svg, line_search_progress_svg, objective_progress_pairs,
    objective_progress_svg, population_matrix_pairs, population_progress_svg, wolfe_conditions_svg,
};
use ndarray::{Array1, Array2, array};
use quick_xml::events::{BytesStart, Event};
use serde_json::Value;
use std::path::Path;

/// One element of a parsed SVG document.
#[derive(Debug, Default)]
struct Node {
    /// Element name.
    name: String,
    /// Attributes as text.
    attributes: Vec<(String, String)>,
    /// Child elements.
    children: Vec<Node>,
    /// Text directly inside the element, still escaped.
    text: String,
}

impl Node {
    /// Return the value of one attribute.
    fn attribute(&self, key: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    /// Return the descendant groups of one role class.
    fn groups<'n>(&'n self, class: &str, found: &mut Vec<&'n Node>) {
        for child in &self.children {
            if child.name == "g" && child.attribute("class") == Some(class) {
                found.push(child);
            }
            child.groups(class, found);
        }
    }

    /// Return the descendant elements of one name.
    fn elements<'n>(&'n self, name: &str, found: &mut Vec<&'n Node>) {
        for child in &self.children {
            if child.name == name {
                found.push(child);
            }
            child.elements(name, found);
        }
    }

    /// Return the number of descendant groups of one role class.
    fn group_count(&self, class: &str) -> usize {
        let mut found = Vec::new();
        self.groups(class, &mut found);
        found.len()
    }

    /// Return the number of marks (child elements) in the groups of one role class.
    fn marks(&self, class: &str) -> usize {
        let mut found = Vec::new();
        self.groups(class, &mut found);
        found.iter().map(|group| group.children.len()).sum()
    }

    /// Return the nested panel documents of a composed figure, without a legend cell.
    fn panels(&self) -> Vec<&Node> {
        self.children
            .iter()
            .filter(|c| {
                c.name == "svg"
                    && !c
                        .children
                        .iter()
                        .any(|g| g.attribute("class") == Some("figure-legend"))
            })
            .collect()
    }

    /// Return all text of the element and its descendants.
    fn all_text(&self) -> String {
        let mut text = self.text.clone();
        for child in &self.children {
            text.push_str(&child.all_text());
        }
        text
    }
}

/// Convert one opening tag into a node without children.
fn node(tag: &BytesStart<'_>) -> Node {
    Node {
        name: String::from_utf8_lossy(tag.name().as_ref()).into_owned(),
        attributes: tag
            .attributes()
            .map(|attribute| {
                let attribute = attribute.unwrap();
                (
                    String::from_utf8_lossy(attribute.key.as_ref()).into_owned(),
                    String::from_utf8_lossy(&attribute.value).into_owned(),
                )
            })
            .collect(),
        ..Node::default()
    }
}

/// Parse a generated SVG document into its root element; the parse fails on malformed XML.
fn parse(plot: &SvgPlot) -> Node {
    let mut reader = quick_xml::Reader::from_str(&plot.svg);
    let mut stack = vec![Node::default()];
    loop {
        match reader.read_event().unwrap() {
            Event::Start(tag) => stack.push(node(&tag)),
            Event::Empty(tag) => {
                let leaf = node(&tag);
                stack.last_mut().unwrap().children.push(leaf);
            }
            Event::End(_) => {
                let closed = stack.pop().unwrap();
                stack.last_mut().unwrap().children.push(closed);
            }
            Event::Text(text) => stack
                .last_mut()
                .unwrap()
                .text
                .push_str(&String::from_utf8_lossy(text.as_ref())),
            Event::Eof => break,
            _ => {}
        }
    }
    stack.pop().unwrap().children.remove(0)
}

/// Return the root width and height of a document.
fn root_size(plot: &SvgPlot) -> (String, String) {
    let root = parse(plot);
    (
        root.attribute("width").unwrap().to_string(),
        root.attribute("height").unwrap().to_string(),
    )
}

/// Read one reference-vector file of the crate.
fn vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode one number, including the nonfinite tags of the plan files.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("not a number: {other:?}"),
    }
}

/// Owned arrays of a gradient fixture: the start and, per step, points, gradient, and direction.
struct GradientFixture {
    initial: Array1<f64>,
    steps: Vec<[Array1<f64>; 4]>,
    lower: Array1<f64>,
    upper: Array1<f64>,
}

impl GradientFixture {
    /// Return three steps from the origin with bounds `[-1, 3]` and the given third coordinates.
    fn new(third: Option<[f64; 4]>) -> Self {
        let path2 = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]];
        let row = |k: usize| -> Array1<f64> {
            match third {
                Some(z) => array![path2[k][0], path2[k][1], z[k]],
                None => array![path2[k][0], path2[k][1]],
            }
        };
        let n = if third.is_some() { 3 } else { 2 };
        Self {
            initial: row(0),
            steps: (0..3)
                .map(|k| {
                    let (start, end) = (row(k), row(k + 1));
                    [start.clone(), end.clone(), &start - &end, &end - &start]
                })
                .collect(),
            lower: Array1::from_elem(n, -1.0),
            upper: Array1::from_elem(n, 3.0),
        }
    }

    /// Return the borrowed steps with iterations 1, 2, 3.
    fn steps(&self) -> Vec<GradientStep<'_>> {
        self.steps
            .iter()
            .enumerate()
            .map(|(k, [start, end, gradient, direction])| GradientStep {
                iteration: k + 1,
                starting_point: start.view(),
                point: end.view(),
                gradient: gradient.view(),
                search_direction: direction.view(),
            })
            .collect()
    }
}

/// Each gradient progress frame reveals one more accepted design and keeps the static root size.
#[test]
fn gradient_progress_reveals_one_more_accepted_design_per_frame() {
    let fixture = GradientFixture::new(None);
    let steps = fixture.steps();
    let data = GradientProgressData {
        initial_point: fixture.initial.view(),
        steps: &steps,
        lower: fixture.lower.view(),
        upper: fixture.upper.view(),
        contour: None,
    };
    let options = GradientProgressOptions::default();
    let plot = FigureOptions::default();
    let static_view = gradient_progress_svg(&data, None, &options, &plot).unwrap();
    assert_eq!(data.frame_count(), 3);
    for k in 0..3 {
        let frame = gradient_progress_svg(&data, Some(k), &options, &plot).unwrap();
        // Two step designs and two arrows in the local view, and k + 2 path designs.
        assert_eq!(frame.plotted, k + 6, "frame {k}");
        assert_eq!(frame.skipped, 0);
        let root = parse(&frame);
        assert_eq!(root.marks("final-design") > 0, k == 2, "frame {k}");
        assert!(root.all_text().contains(&format!("iteration {}", k + 1)));
        assert_eq!(root_size(&frame), root_size(&static_view));
    }
    assert!(gradient_progress_svg(&data, Some(3), &options, &plot).is_err());
}

/// Both gradient panels draw their grid above the objective bands, as a Matplotlib axes does.
#[test]
fn gradient_panels_draw_the_grid_above_the_objective_bands() {
    let fixture = GradientFixture::new(None);
    let steps = fixture.steps();
    let nodes: Vec<f64> = vec![-1.0, 0.0, 1.0, 2.0, 3.0];
    let values =
        Array2::from_shape_fn((5, 5), |(j, i)| (nodes[i] - 2.0).powi(2) + nodes[j].powi(2));
    let grid = LandscapeGrid::from_values(0, 1, nodes.clone(), nodes, values).unwrap();
    let levels = grid.quantile_levels(6).unwrap();
    let contour = grid.background(&levels, &FieldLimits::default()).unwrap();
    let data = GradientProgressData {
        initial_point: fixture.initial.view(),
        steps: &steps,
        lower: fixture.lower.view(),
        upper: fixture.upper.view(),
        contour: Some(&contour),
    };
    let options = GradientProgressOptions::default();
    let svg = gradient_progress_svg(&data, Some(0), &options, &FigureOptions::default())
        .unwrap()
        .svg;
    // The local view and the global panel each draw their bands and then a grid.
    let band = "class=\"objective-band\"";
    let panels: Vec<&str> = svg
        .split("<svg x=\"")
        .filter(|panel| panel.contains(band))
        .collect();
    assert_eq!(panels.len(), 2);
    for panel in panels {
        let after_bands = &panel[panel.rfind(band).unwrap()..];
        assert!(after_bands.contains("class=\"grid\""));
    }
}

/// Three-dimensional gradient progress frames keep the root size of the static view.
#[test]
fn gradient_progress_frames_keep_one_size_in_three_dimensions() {
    let fixture = GradientFixture::new(Some([0.0, 0.5, 1.0, 1.5]));
    let steps = fixture.steps();
    let data = GradientProgressData {
        initial_point: fixture.initial.view(),
        steps: &steps,
        lower: fixture.lower.view(),
        upper: fixture.upper.view(),
        contour: None,
    };
    let options = GradientProgressOptions::default();
    let plot = FigureOptions::default();
    let size = root_size(&gradient_progress_svg(&data, None, &options, &plot).unwrap());
    for k in 0..3 {
        let frame = gradient_progress_svg(&data, Some(k), &options, &plot).unwrap();
        assert_eq!(root_size(&frame), size, "frame {k}");
        assert_eq!(frame.plotted, k + 6, "frame {k}");
    }
}

/// The projected three-dimensional gradient shaft is short-dashed ("3 2") with butt caps.
#[test]
fn gradient_progress_dashes_the_projected_shaft_in_three_dimensions() {
    let fixture = GradientFixture::new(Some([0.0, 0.5, 1.0, 1.5]));
    let steps = fixture.steps();
    let data = GradientProgressData {
        initial_point: fixture.initial.view(),
        steps: &steps,
        lower: fixture.lower.view(),
        upper: fixture.upper.view(),
        contour: None,
    };
    let plot = gradient_progress_svg(
        &data,
        None,
        &GradientProgressOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    let root = parse(&plot);
    let mut paths = Vec::new();
    root.elements("path", &mut paths);
    // The legend key is a horizontal "h20" path; a projected scene line uses a line-to command.
    let shafts: Vec<&&Node> = paths
        .iter()
        .filter(|path| {
            path.attribute("stroke-dasharray") == Some("3 2")
                && path.attribute("d").is_some_and(|d| d.contains(['L', 'l']))
        })
        .collect();
    assert_eq!(shafts.len(), 1, "one gradient shaft in the local view");
    assert_eq!(shafts[0].attribute("stroke-linecap"), Some("butt"));
}

/// One-variable and four-variable gradient data are input errors.
#[test]
fn gradient_progress_rejects_unsupported_dimensions() {
    for n in [1, 4] {
        let start = Array1::zeros(n);
        let end = Array1::ones(n);
        let steps = [GradientStep {
            iteration: 1,
            starting_point: start.view(),
            point: end.view(),
            gradient: end.view(),
            search_direction: end.view(),
        }];
        let (lower, upper) = (Array1::from_elem(n, -2.0), Array1::from_elem(n, 2.0));
        let data = GradientProgressData {
            initial_point: start.view(),
            steps: &steps,
            lower: lower.view(),
            upper: upper.view(),
            contour: None,
        };
        let result = gradient_progress_svg(
            &data,
            None,
            &GradientProgressOptions::default(),
            &FigureOptions::default(),
        );
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{n}"
        );
    }
}

/// A NaN gradient entry counts one skipped arrow and draws no gradient arrow.
#[test]
fn gradient_progress_omits_and_counts_a_nonfinite_gradient() {
    let (start, end) = (array![0.0, 0.0], array![1.0, 0.5]);
    let gradient = array![f64::NAN, 1.0];
    let direction = array![1.0, 0.5];
    let steps = [GradientStep {
        iteration: 1,
        starting_point: start.view(),
        point: end.view(),
        gradient: gradient.view(),
        search_direction: direction.view(),
    }];
    let (lower, upper) = (array![-1.0, -1.0], array![2.0, 2.0]);
    let data = GradientProgressData {
        initial_point: start.view(),
        steps: &steps,
        lower: lower.view(),
        upper: upper.view(),
        contour: None,
    };
    let plot = gradient_progress_svg(
        &data,
        None,
        &GradientProgressOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    assert_eq!(plot.skipped, 1);
    let root = parse(&plot);
    assert_eq!(root.group_count("gradient-arrow"), 0);
    assert_eq!(root.group_count("search-direction-arrow"), 1);
}

/// A step length in power form reads as a power in the local-view note, not as escaped markup.
#[test]
fn gradient_progress_note_writes_a_small_step_length_as_a_power() {
    let (start, end) = (array![0.0, 0.0], array![4.6e-5, 0.0]);
    let (gradient, direction) = (array![-1.0, 0.0], array![1.0, 0.0]);
    let steps = [GradientStep {
        iteration: 1,
        starting_point: start.view(),
        point: end.view(),
        gradient: gradient.view(),
        search_direction: direction.view(),
    }];
    let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
    let data = GradientProgressData {
        initial_point: start.view(),
        steps: &steps,
        lower: lower.view(),
        upper: upper.view(),
        contour: None,
    };
    let plot = gradient_progress_svg(
        &data,
        Some(0),
        &GradientProgressOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    assert!(
        !plot.svg.contains("&lt;tspan"),
        "escaped markup in the note"
    );
    assert!(parse(&plot).all_text().contains("4.6×10"));
}

/// Every line search case of the reference vector gives the recorded selection and phases.
#[test]
fn line_search_selection_matches_reference_vectors() {
    let file = vectors("G127-line-search-selection.json");
    for case in file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let phases: Vec<String> = case["trials"]
            .as_array()
            .unwrap()
            .iter()
            .map(|trial| trial["phase"].as_str().unwrap().to_string())
            .collect();
        let trials: Vec<LineSearchTrial<'_>> = case["trials"]
            .as_array()
            .unwrap()
            .iter()
            .zip(&phases)
            .map(|(trial, phase)| LineSearchTrial {
                step_size: number(&trial["step_size"]),
                objective_value: trial["objective_value"].as_f64(),
                phase,
            })
            .collect();
        let trace = LineSearchTrace {
            iteration: 4,
            trials: &trials,
            search_step_size: number(&case["search_step_size"]),
            design_step_size: number(&case["design_step_size"]),
            converged: case["converged"].as_bool().unwrap(),
            selected_objective_value: number(&case["selected_objective_value"]),
        };
        assert_eq!(trace.selection().as_str(), case["selection"], "{name}");
        assert_eq!(
            trace.selected_trial(),
            case["selected_trial"].as_u64().map(|i| i as usize),
            "{name}"
        );
        let steps = trace.curve_step_sizes(2).unwrap();
        assert!(
            (steps[1] - number(&case["maximum_step"])).abs() <= 1e-15,
            "{name}"
        );
        let root = parse(
            &line_search_progress_svg(&trace, None, None, &FigureOptions::default()).unwrap(),
        );
        let mut expected: Vec<(String, usize)> = Vec::new();
        for category in case["categories"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
        {
            let class = format!("trial-{}", category.replace(' ', "-"));
            match expected.iter_mut().find(|(c, _)| *c == class) {
                Some((_, count)) => *count += 1,
                None => expected.push((class, 1)),
            }
        }
        for (class, count) in &expected {
            assert_eq!(root.marks(class), *count, "{name}: {class}");
        }
        assert_eq!(root.marks("selected-step"), 1, "{name}");
    }
}

/// The same accepted trial passes both tests. Decades of step size remain equally spaced.
#[test]
fn wolfe_scales_wide_steps_once_in_both_panels() {
    let trials = [0.0, 0.01, 0.1, 1.0].map(|step: f64| WolfeTrial {
        step_size: step,
        objective_value: Some((step - 1.0).powi(2)),
        directional_derivative: Some(2.0 * (step - 1.0)),
        armijo_change: -0.2 * step,
    });
    let trace = WolfeTrace {
        trials: &trials,
        slope_lower: -0.6,
        slope_upper: Some(0.6),
        relaxed_change: None,
        acceptance_condition: Some("strong-wolfe"),
    };
    let root = parse(&wolfe_conditions_svg(&trace, &FigureOptions::default()).unwrap());
    let panels = root.panels();
    let positions = |panel: &Node| {
        class_marks(panel, "pass")
            .iter()
            .map(|m| m.attribute("cx").unwrap().parse::<f64>().unwrap())
            .collect::<Vec<_>>()
    };
    let changes = positions(panels[0]);
    assert_eq!(changes.len(), 3);
    assert!(changes[0] < changes[1] && equally_spaced(&changes, 0.02));
    assert_eq!(positions(panels[1]), changes[2..]);
    assert_eq!(panels[1].group_count("fail"), 2);
    assert_eq!(root.group_count("selected-step"), 2);
}

/// A failed slope test can accompany acceptance only at the first bound.
#[test]
fn wolfe_keeps_the_failed_curvature_mark_at_the_bound() {
    let trials = [0., 0.25].map(|step| WolfeTrial {
        step_size: step,
        objective_value: Some(-step),
        directional_derivative: Some(-1.),
        armijo_change: -0.1 * step,
    });
    let mut trace = WolfeTrace {
        trials: &trials,
        slope_lower: -0.9,
        slope_upper: Some(0.9),
        relaxed_change: None,
        acceptance_condition: Some("bound-endpoint"),
    };
    let figure = FigureOptions::default();
    let root = parse(&wolfe_conditions_svg(&trace, &figure).unwrap());
    assert_eq!(root.panels()[1].group_count("fail"), 1);
    assert_eq!(root.group_count("selected-step"), 2);
    trace.acceptance_condition = Some("strong-wolfe");
    assert!(wolfe_conditions_svg(&trace, &figure).is_err());
    trace.acceptance_condition = None;
    let rejected = parse(&wolfe_conditions_svg(&trace, &figure).unwrap());
    assert_eq!(rejected.group_count("selected-step"), 0);
}

/// The objective axis follows the `AutoLocator` rule: on a 640 by 453 figure, an objective
/// range from 0 to 30 has a tick and a label at every multiple of 5.
#[test]
fn line_search_objective_axis_labels_every_tick_of_the_automatic_step() {
    let trials =
        [(0.0, 30.0), (0.5, 12.0), (1.0, 0.0)].map(|(step_size, objective)| LineSearchTrial {
            step_size,
            objective_value: Some(objective),
            phase: "bracketing",
        });
    let trace = LineSearchTrace {
        iteration: 1,
        trials: &trials,
        search_step_size: 1.0,
        design_step_size: 1.0,
        converged: true,
        selected_objective_value: 0.0,
    };
    let figure = FigureOptions {
        width: 640,
        height: 453,
        ..FigureOptions::default()
    };
    let plot = line_search_progress_svg(&trace, None, None, &figure).unwrap();
    // The vertical tick labels are the only text that ends at its anchor.
    let labels: Vec<&str> = plot
        .svg
        .split("text-anchor=\"end\">")
        .skip(1)
        .map(|rest| rest.split('<').next().unwrap())
        .collect();
    assert_eq!(labels, ["0", "5", "10", "15", "20", "25", "30"]);
}

/// The selected trial stays inside the data rectangle when both axes use logarithmic scaling.
#[test]
fn line_search_scales_each_coordinate_once() {
    let trials =
        [(0.0, 20.0), (0.001, 19.0), (0.2, 0.001)].map(|(step_size, value)| LineSearchTrial {
            step_size,
            objective_value: Some(value),
            phase: "bracketing",
        });
    let trace = LineSearchTrace {
        iteration: 1,
        trials: &trials,
        search_step_size: 0.2,
        design_step_size: 0.2,
        converged: true,
        selected_objective_value: 0.001,
    };
    let plot = line_search_progress_svg(&trace, None, None, &FigureOptions::default()).unwrap();
    let root = parse(&plot);
    let mut groups = Vec::new();
    root.groups("selected-step", &mut groups);
    let mut rings = Vec::new();
    groups[0].elements("circle", &mut rings);
    assert!(!rings.is_empty(), "the accepted step must remain visible");
    let mut clips = Vec::new();
    root.elements("clipPath", &mut clips);
    let clip = clips
        .iter()
        .find(|c| c.attribute("id") == Some("data"))
        .unwrap();
    let rect = &clip.children[0];
    let read = |node: &Node, key| node.attribute(key).unwrap().parse::<f64>().unwrap();
    for (center, origin, size) in [("cx", "x", "width"), ("cy", "y", "height")] {
        let start = read(rect, origin);
        let coordinate = read(rings[0], center);
        assert!(
            (start..=start + read(rect, size)).contains(&coordinate),
            "{center} = {coordinate}"
        );
    }
}

/// Line search frame `j` reveals the first `j + 1` trials and one selected-step line.
#[test]
fn line_search_frames_reveal_trials_in_order() {
    let trials = [
        LineSearchTrial {
            step_size: 0.5,
            objective_value: Some(0.8),
            phase: "bracketing",
        },
        LineSearchTrial {
            step_size: 1.0,
            objective_value: Some(0.9),
            phase: "bracketing",
        },
        LineSearchTrial {
            step_size: 0.8,
            objective_value: Some(0.6),
            phase: "sectioning",
        },
        LineSearchTrial {
            step_size: 0.7,
            objective_value: Some(0.55),
            phase: "sectioning",
        },
    ];
    let trace = LineSearchTrace {
        iteration: 2,
        trials: &trials,
        search_step_size: 0.7,
        design_step_size: 0.7,
        converged: true,
        selected_objective_value: 0.55,
    };
    for j in 0..4 {
        let plot =
            line_search_progress_svg(&trace, None, Some(j), &FigureOptions::default()).unwrap();
        let root = parse(&plot);
        let markers = root.marks("trial-bracketing")
            + root.marks("trial-sectioning")
            + root.marks("selected-step");
        assert_eq!(markers, j + 1, "frame {j}");
        assert_eq!(root.marks("trial-guide"), j + 1, "frame {j}");
        assert_eq!(root.marks("selected-step-line"), 1, "frame {j}");
        assert_eq!(plot.plotted, j + 1);
    }
}

/// Constraint progress marks infeasible and feasible records by shape in every panel.
#[test]
fn constraint_progress_marks_feasibility_in_every_panel() {
    let path = array![[0.0, 0.0], [1.0, 1.0], [1.5, 0.5]];
    let records = [
        ConstraintRecord {
            path_row: 1,
            violation: 0.5,
            feasible: false,
        },
        ConstraintRecord {
            path_row: 2,
            violation: 0.0,
            feasible: true,
        },
    ];
    let (lower, upper) = (array![-1.0, -1.0], array![2.0, 2.0]);
    let data = ConstraintProgressData {
        path: path.view(),
        iterations: &[0, 1, 2],
        objective: &[0.0, 2.0, 2.5],
        records: &records,
        lower: lower.view(),
        upper: upper.view(),
        tolerance: Some(1e-6),
        contour: None,
        constraints: None,
    };
    let plot = constraint_progress_svg(
        &data,
        None,
        &ConstraintProgressOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    let root = parse(&plot);
    let panels = root.panels();
    assert_eq!(panels.len(), 3);
    for panel in &panels {
        assert_eq!(panel.marks("infeasible-design"), 1);
        assert_eq!(panel.marks("feasible-design"), 1);
    }
    assert_eq!(panels[0].marks("latest-design"), 1);
    let frames = (0..3).map(|k| {
        constraint_progress_svg(
            &data,
            Some(k),
            &ConstraintProgressOptions::default(),
            &FigureOptions::default(),
        )
        .unwrap()
    });
    for frame in frames {
        assert_eq!(root_size(&frame), root_size(&plot));
    }
}

/// Objective progress pairs and the truncation title match the reference vectors.
#[test]
fn objective_progress_pairs_match_reference_vectors() {
    let file = vectors("G130-objective-progress-pairs.json");
    for case in file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let dimension = case["dimension"].as_u64().unwrap() as usize;
        let selected: Option<Vec<[usize; 2]>> = case["selected_pairs"].as_array().map(|pairs| {
            pairs
                .iter()
                .map(|pair| {
                    [
                        pair[0].as_u64().unwrap() as usize,
                        pair[1].as_u64().unwrap() as usize,
                    ]
                })
                .collect()
        });
        let budget = case["panel_budget"].as_u64().map(|b| b as usize);
        let result = objective_progress_pairs(dimension, selected.as_deref(), budget);
        if case.get("error").is_some() {
            assert!(
                matches!(result, Err(DesignOptError::InvalidInput(_))),
                "{name}"
            );
            continue;
        }
        let (pairs, available) = result.unwrap();
        let expected: Vec<[usize; 2]> = case["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| {
                [
                    pair[0].as_u64().unwrap() as usize,
                    pair[1].as_u64().unwrap() as usize,
                ]
            })
            .collect();
        assert_eq!(pairs, expected, "{name}");
        assert_eq!(
            available as u64,
            case["available"].as_u64().unwrap(),
            "{name}"
        );
        if let Some(algorithm) = case["algorithm"].as_str() {
            let rows = 3;
            let path = Array2::from_shape_fn((rows, dimension), |(r, _)| 0.8 - 0.2 * r as f64);
            let (lower, upper) = (
                Array1::from_elem(dimension, -1.0),
                Array1::from_elem(dimension, 1.0),
            );
            let data = ObjectiveProgressData {
                path: path.view(),
                iterations: &[0, 1, 2],
                objective: &[4.0, 2.0, 1.0],
                lower: lower.view(),
                upper: upper.view(),
                populations: None,
                contours: &[],
            };
            let options = ObjectiveProgressOptions {
                algorithm: Some(algorithm.into()),
                selected_pairs: selected.clone(),
                panel_budget: budget,
                ..ObjectiveProgressOptions::default()
            };
            let plot =
                objective_progress_svg(&data, None, &options, &FigureOptions::default()).unwrap();
            let title = case["title"].as_str().unwrap();
            assert!(parse(&plot).all_text().contains(title), "{name}");
            assert!(title.contains(case["title_note"].as_str().unwrap()));
        }
    }
}

/// A one-panel budget stores no hidden pairs, and an overflowing pair count is an input error.
#[test]
fn objective_progress_pairs_store_only_the_shown_pairs() {
    let (pairs, available) = objective_progress_pairs(2000, None, Some(1)).unwrap();
    assert!(pairs.is_empty());
    assert!(pairs.capacity() <= 64, "capacity {}", pairs.capacity());
    assert_eq!(available, 1_999_000);
    let (pairs, available) = objective_progress_pairs(2000, None, Some(4)).unwrap();
    assert_eq!(pairs, [[0, 1], [0, 2], [0, 3]]);
    assert_eq!(available, 1_999_000);
    assert!(matches!(
        objective_progress_pairs(usize::MAX, None, Some(2)),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// More than 63 pairs are rejected from the pair counts alone, before reading or storing pairs.
#[cfg(target_pointer_width = "64")]
#[test]
fn objective_progress_rejects_too_many_pairs_before_reading_or_storing_them() {
    // Zero-stride views give 2^32 coordinates without memory; the pairs could never be stored.
    let dimension = 1_usize << 32;
    let start = Array2::from_elem((1, 1), 0.5);
    // The bounds are inverted on purpose: a view that read them first would report them instead.
    let (lower, upper) = (Array1::from_elem(1, 1.0), Array1::from_elem(1, -1.0));
    let data = ObjectiveProgressData {
        path: start.broadcast((1, dimension)).unwrap(),
        iterations: &[0],
        objective: &[1.0],
        lower: lower.broadcast(dimension).unwrap(),
        upper: upper.broadcast(dimension).unwrap(),
        populations: None,
        contours: &[],
    };
    let selected: Vec<[usize; 2]> = (1..=64).map(|b| [0, b]).collect();
    let all_pairs = "shows 9223372034707292160 pairs; at most 63 fit one figure";
    for (selected_pairs, panel_budget, expected) in [
        (None, None, all_pairs),
        (None, Some(usize::MAX), all_pairs),
        (Some(selected.clone()), None, "shows 64 pairs"),
        (Some(selected), Some(66), "shows 64 pairs"),
    ] {
        let options = ObjectiveProgressOptions {
            selected_pairs,
            panel_budget,
            ..ObjectiveProgressOptions::default()
        };
        match objective_progress_svg(&data, None, &options, &FigureOptions::default()) {
            Err(DesignOptError::InvalidInput(message)) => {
                assert!(message.contains(expected), "{message}")
            }
            other => panic!("expected the panel-bound error, got {other:?}"),
        }
    }
}

/// Display limits beyond the floating-point range are an input error.
#[test]
fn design_limits_reject_limits_beyond_the_floating_point_range() {
    for (lower, upper, history, use_design_space_limits) in [
        (f64::MAX, f64::MAX, &[][..], true),
        (f64::NEG_INFINITY, f64::INFINITY, &[f64::MAX][..], false),
        (
            f64::NEG_INFINITY,
            f64::INFINITY,
            &[-f64::MAX, f64::MAX][..],
            true,
        ),
    ] {
        assert!(
            matches!(
                design_limits(lower, upper, history, use_design_space_limits),
                Err(DesignOptError::InvalidInput(_))
            ),
            "{lower} {upper} {history:?}"
        );
    }
}

/// Every case of `G130-design-limits.json` gives the recorded display limits.
#[test]
fn design_limits_match_reference_vectors() {
    let file = vectors("G130-design-limits.json");
    for case in file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let history: Vec<f64> = case["history"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        let (low, high) = design_limits(
            number(&case["lower"]),
            number(&case["upper"]),
            &history,
            case["use_design_space_limits"].as_bool().unwrap(),
        )
        .unwrap();
        for (actual, expected) in [(low, &case["limits"][0]), (high, &case["limits"][1])] {
            let expected = number(expected);
            assert!(
                (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "{name}: {actual} versus {expected}"
            );
        }
    }
}

/// Objective progress frame `k` shows `k + 1` designs and one step arrow from `k = 1` on.
#[test]
fn objective_progress_frames_reveal_designs_and_move_the_arrow() {
    let path = array![
        [0.8, 0.8, 0.8],
        [0.5, 0.6, 0.4],
        [0.2, 0.3, 0.1],
        [0.0, 0.1, -0.1]
    ];
    let (lower, upper) = (array![-1.0, -1.0, -1.0], array![1.0, 1.0, 1.0]);
    let data = ObjectiveProgressData {
        path: path.view(),
        iterations: &[0, 1, 2, 3],
        objective: &[1.92, 0.77, 0.14, 0.02],
        lower: lower.view(),
        upper: upper.view(),
        populations: None,
        contours: &[],
    };
    let options = ObjectiveProgressOptions::default();
    let plot = FigureOptions::default();
    let size = root_size(&objective_progress_svg(&data, None, &options, &plot).unwrap());
    for k in 0..4 {
        let frame = objective_progress_svg(&data, Some(k), &options, &plot).unwrap();
        assert_eq!(root_size(&frame), size);
        let root = parse(&frame);
        let pair_panels: Vec<&Node> = root
            .panels()
            .into_iter()
            .filter(|panel| panel.group_count("design-path") == 1)
            .collect();
        assert_eq!(pair_panels.len(), 3);
        for panel in pair_panels {
            assert_eq!(panel.marks("recorded-design"), k + 1, "frame {k}");
            assert_eq!(
                panel.group_count("step-arrow"),
                usize::from(k >= 1),
                "frame {k}"
            );
        }
    }
}

/// `max_points` counts every population of the static view, but one population per frame.
#[test]
fn objective_progress_counts_every_static_population_against_max_points() {
    let path = array![[0.8, 0.8], [0.4, 0.4], [0.0, 0.0]];
    let population = Array2::<f64>::zeros((4, 2));
    let populations = [population.view(), population.view(), population.view()];
    let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
    let data = ObjectiveProgressData {
        path: path.view(),
        iterations: &[0, 1, 2],
        objective: &[1.0, 0.5, 0.1],
        lower: lower.view(),
        upper: upper.view(),
        populations: Some(&populations),
        contours: &[],
    };
    let options = ObjectiveProgressOptions::default();
    // One pair panel: the static view needs 3 + 12 + 1 + 3 = 19 records, a frame 3 + 4 + 1 + 3 = 11.
    let plot = FigureOptions {
        max_points: 15,
        ..FigureOptions::default()
    };
    assert!(matches!(
        objective_progress_svg(&data, None, &options, &plot),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(objective_progress_svg(&data, Some(2), &options, &plot).is_ok());
}

/// Return the marks (child elements) of the groups of one role class in one panel.
fn class_marks<'n>(panel: &'n Node, class: &str) -> Vec<&'n Node> {
    let mut found = Vec::new();
    panel.groups(class, &mut found);
    found
        .iter()
        .flat_map(|group| group.children.iter())
        .collect()
}

/// Return the vertical screen coordinate of the first point of a path mark (`d="M{x},{y}..."`).
fn path_start_y(mark: &Node) -> f64 {
    let d = mark.attribute("d").unwrap();
    let start = d.trim_start_matches('M');
    let end = start.find(['l', 'L', 'V', 'H', 'M']).unwrap();
    start[..end].split(',').nth(1).unwrap().parse().unwrap()
}

/// Assert that consecutive values are equally spaced within `tolerance`.
fn equally_spaced(values: &[f64], tolerance: f64) -> bool {
    values
        .windows(3)
        .all(|w| ((w[1] - w[0]) - (w[2] - w[1])).abs() <= tolerance)
}

/// Wide objective and violation histories get logarithmic axes.
#[test]
fn constraint_progress_draws_wide_values_on_logarithmic_axes() {
    let path = array![[0.0, 0.0], [0.2, 0.1], [0.4, 0.2], [0.6, 0.3], [0.8, 0.4]];
    let violations = [1e-2, 1e-3, 1e-4, 0.0];
    let records: Vec<ConstraintRecord> = violations
        .iter()
        .enumerate()
        .map(|(k, &violation)| ConstraintRecord {
            path_row: k + 1,
            violation,
            feasible: violation <= 1e-6,
        })
        .collect();
    let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
    let data = ConstraintProgressData {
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
    let plot = constraint_progress_svg(
        &data,
        None,
        &ConstraintProgressOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    let root = parse(&plot);
    let panels = root.panels();
    for panel in &panels[1..] {
        let centers: Vec<f64> = class_marks(panel, "infeasible-design")
            .into_iter()
            .map(path_start_y)
            .collect();
        assert_eq!(centers.len(), 3);
        // Objectives 1e3, 1e2, 10 and violations 1e-2, 1e-3, 1e-4 are even only on log axes.
        assert!(equally_spaced(&centers, 0.05), "{centers:?}");
    }
    let text = root.all_text();
    assert!(text.contains("scale: linear up to") && text.contains("logarithmic above"));
    assert!(!text.contains("violations span more than two decades"));
    assert!(!text.contains("a linear axis compresses late progress"));
}

/// A violation axis limit beyond the floating-point range is an input error.
#[test]
fn constraint_progress_rejects_a_violation_axis_beyond_the_floating_point_range() {
    let path = array![[0.0, 0.0], [0.5, 0.5]];
    let records = [ConstraintRecord {
        path_row: 1,
        violation: 1e307,
        feasible: false,
    }];
    let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
    let data = ConstraintProgressData {
        path: path.view(),
        iterations: &[0, 1],
        objective: &[1.0, 0.5],
        records: &records,
        lower: lower.view(),
        upper: upper.view(),
        tolerance: Some(1e-6),
        contour: None,
        constraints: None,
    };
    let result = constraint_progress_svg(
        &data,
        None,
        &ConstraintProgressOptions::default(),
        &FigureOptions::default(),
    );
    let Err(DesignOptError::InvalidInput(message)) = result else {
        panic!("an infinite violation axis limit must be rejected");
    };
    assert_eq!(
        message,
        "the violation axis limit exceeds the floating-point range"
    );
}

/// The objective panel follows the DesignOptPy `line`, `stem`, and `semilogx` renderers.
#[test]
fn objective_progress_line_types_follow_the_designoptpy_renderers() {
    let path = array![[0.8, 0.6], [0.4, 0.3], [0.1, 0.05], [0.0, 0.0]];
    let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
    let data = ObjectiveProgressData {
        path: path.view(),
        iterations: &[0, 1, 2, 3],
        objective: &[1000.0, 100.0, 10.0, 1.0],
        lower: lower.view(),
        upper: upper.view(),
        populations: None,
        contours: &[],
    };
    let draw = |line_type: HistoryRenderer| {
        let options = ObjectiveProgressOptions {
            line_type,
            ..ObjectiveProgressOptions::default()
        };
        objective_progress_svg(&data, None, &options, &FigureOptions::default()).unwrap()
    };
    let marker_centers = |root: &Node| -> Vec<f64> {
        let panel = root
            .panels()
            .into_iter()
            .find(|panel| panel.group_count("objective-history") == 1)
            .unwrap();
        class_marks(panel, "recorded-design")
            .into_iter()
            .map(|mark| mark.attribute("cy").unwrap().parse().unwrap())
            .collect()
    };
    let line = draw(HistoryRenderer::Line);
    let centers = marker_centers(&parse(&line));
    assert_eq!(centers.len(), 4);
    assert!(equally_spaced(&centers, 0.05), "{centers:?}");
    let stem = parse(&draw(HistoryRenderer::Stem));
    let centers = marker_centers(&stem);
    assert!(!equally_spaced(&centers, 0.05), "{centers:?}");
    let panel = stem
        .panels()
        .into_iter()
        .find(|panel| panel.group_count("objective-history") == 1)
        .unwrap();
    let stems = class_marks(panel, "objective-history");
    assert_eq!(stems.len(), 4);
    for (stem, center) in stems.iter().zip(&centers) {
        let d = stem.attribute("d").unwrap();
        let (_, end) = d.split_once('V').unwrap();
        assert!((end.parse::<f64>().unwrap() - center).abs() <= 0.05, "{d}");
    }
    let semilogx = draw(HistoryRenderer::SemilogX);
    assert_eq!(semilogx.skipped, line.skipped + 1);
    assert_eq!(marker_centers(&parse(&semilogx)).len(), 3);
}

/// Owned populations of a population fixture: the initial population and one generation.
struct PopulationFixture {
    initial: Array2<f64>,
    current: Array2<f64>,
    next: Array2<f64>,
    lower: Array1<f64>,
    upper: Array1<f64>,
}

impl PopulationFixture {
    /// Return four current and four next members of `dimension` variables spread over `[-1, 1]`.
    fn new(dimension: usize) -> Self {
        let current = Array2::from_shape_fn((4, dimension), |(r, c)| {
            -0.75 + 0.5 * r as f64 + 0.05 * c as f64
        });
        let next = current.mapv(|v| 0.6 * v);
        Self {
            initial: current.clone(),
            current,
            next,
            lower: Array1::from_elem(dimension, -1.0),
            upper: Array1::from_elem(dimension, 1.0),
        }
    }

    /// Return the one generation, iteration 1.
    fn frames(&self) -> Vec<PopulationFrame<'_>> {
        vec![PopulationFrame {
            iteration: 1,
            current: self.current.view(),
            next: self.next.view(),
        }]
    }
}

/// Population matrix pairs, the matrix cap, and the title notes match the reference vectors.
#[test]
fn population_matrix_pairs_match_reference_vectors() {
    let file = vectors("G129-population-matrix-pairs.json");
    assert_eq!(
        POPULATION_MATRIX_VARIABLES as u64,
        file["matrix_cap"].as_u64().unwrap()
    );
    let fixture = PopulationFixture::new(8);
    let frames = fixture.frames();
    for case in file["cases"].as_array().unwrap() {
        let dimension = case["dimension"].as_u64().unwrap() as usize;
        let selection: Option<Vec<usize>> = case["selected_variables"]
            .as_array()
            .map(|list| list.iter().map(|v| v.as_u64().unwrap() as usize).collect());
        let pairs = population_matrix_pairs(dimension, selection.as_deref()).unwrap();
        let expected: Vec<[usize; 2]> = case["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                [
                    p[0].as_u64().unwrap() as usize,
                    p[1].as_u64().unwrap() as usize,
                ]
            })
            .collect();
        assert_eq!(pairs, expected, "{case}");
        if dimension == 8 {
            let data = PopulationProgressData {
                frames: &frames,
                initial_population: fixture.initial.view(),
                lower: fixture.lower.view(),
                upper: fixture.upper.view(),
                method: "Differential evolution",
                contour: None,
            };
            let options = PopulationProgressOptions {
                selected_variables: selection,
                ..PopulationProgressOptions::default()
            };
            let plot = population_progress_svg(&data, Some(0), &options, &FigureOptions::default())
                .unwrap();
            let title = parse(&plot)
                .children
                .iter()
                .find(|c| c.name == "title")
                .unwrap()
                .text
                .clone();
            let note = case["title_note"].as_str().unwrap();
            assert!(title.ends_with(note), "{title} lacks {note}");
        }
    }
}

/// Population progress draws the current and next members in every lower-triangle panel.
#[test]
fn population_progress_draws_current_and_next_members_per_panel() {
    let fixture = PopulationFixture::new(3);
    let frames = fixture.frames();
    let data = PopulationProgressData {
        frames: &frames,
        initial_population: fixture.initial.view(),
        lower: fixture.lower.view(),
        upper: fixture.upper.view(),
        method: "Population",
        contour: None,
    };
    let plot = population_progress_svg(
        &data,
        None,
        &PopulationProgressOptions::default(),
        &FigureOptions::default(),
    )
    .unwrap();
    assert_eq!((plot.plotted, plot.skipped), (24, 0));
    let root = parse(&plot);
    let panels = root.panels();
    assert_eq!(panels.len(), 3);
    for panel in panels {
        assert_eq!(panel.marks("current-population"), 4);
        assert_eq!(panel.marks("next-population"), 4);
    }
}

/// A selection beyond the panel bound is rejected before the view reads the data.
#[test]
fn population_progress_rejects_selection_beyond_the_panel_bound() {
    // The populations have 3 columns for 12 bounds, so a data check would give another error.
    let fixture = PopulationFixture::new(3);
    let frames = fixture.frames();
    let (lower, upper) = (Array1::from_elem(12, -1.0), Array1::from_elem(12, 1.0));
    let data = PopulationProgressData {
        frames: &frames,
        initial_population: fixture.initial.view(),
        lower: lower.view(),
        upper: upper.view(),
        method: "Population",
        contour: None,
    };
    let options = PopulationProgressOptions {
        selected_variables: Some((0..12).collect()),
        ..PopulationProgressOptions::default()
    };
    let Err(DesignOptError::InvalidInput(message)) =
        population_progress_svg(&data, None, &options, &FigureOptions::default())
    else {
        panic!("12 variables must be rejected");
    };
    assert_eq!(
        message,
        "population matrix of 12 variables needs 66 panels; select at most 11 variables"
    );
}

/// A narrow population figure wraps its count note, so the omitted count stays inside it.
#[test]
fn narrow_population_figure_wraps_its_count_note() {
    let current = array![[0.2, 0.3], [f64::NAN, 0.4]];
    let next = array![[0.5, 0.6]];
    let frames = [PopulationFrame {
        iteration: 1,
        current: current.view(),
        next: next.view(),
    }];
    let initial = array![[0.2, 0.3], [0.4, 0.5]];
    let (lower, upper) = (array![0.0, 0.0], array![1.0, 1.0]);
    let data = PopulationProgressData {
        frames: &frames,
        initial_population: initial.view(),
        lower: lower.view(),
        upper: upper.view(),
        method: "Population",
        contour: None,
    };
    // A large note size makes the one-line note wider than the figure.
    let figure = FigureOptions {
        width: 340,
        height: 350,
        legend_font_size: 24.0,
        ..FigureOptions::default()
    };
    let plot = population_progress_svg(&data, None, &PopulationProgressOptions::default(), &figure)
        .unwrap();
    let root = parse(&plot);
    let mut texts = Vec::new();
    root.elements("text", &mut texts);
    // The note lines are the texts at the note size in the note color.
    let lines: Vec<&Node> = texts
        .into_iter()
        .filter(|text| {
            text.attribute("font-size")
                .and_then(|size| size.parse::<f64>().ok())
                == Some(24.0)
                && text
                    .attribute("fill")
                    .is_some_and(|fill| fill.eq_ignore_ascii_case("#444444"))
        })
        .collect();
    assert!(lines.len() >= 2, "the count note does not wrap");
    let note: Vec<String> = lines.iter().map(|line| line.all_text()).collect();
    assert!(
        note.join(" ")
            .starts_with("current and next members shown: 2;")
    );
    assert!(note.last().unwrap().ends_with("nonfinite: 1"));
    let height: f64 = root.attribute("height").unwrap().parse().unwrap();
    let last: f64 = lines
        .last()
        .unwrap()
        .attribute("y")
        .unwrap()
        .parse()
        .unwrap();
    assert!(last < height, "the last note line lies outside the figure");
}

/// Return the root width and the `(x, y)` corner of each panel of a composed figure.
fn panel_corners(plot: &SvgPlot) -> (f64, Vec<(f64, f64)>) {
    let root = parse(plot);
    let number = |node: &Node, key: &str| -> f64 { node.attribute(key).unwrap().parse().unwrap() };
    let corners = root
        .panels()
        .iter()
        .map(|panel| (number(panel, "x"), number(panel, "y")))
        .collect();
    (number(&root, "width"), corners)
}

/// The gradient and objective pairs fill the view width: side by side at full width, stacked in
/// a single column.
#[test]
fn progress_pairs_fit_the_view_width() {
    use designopt_plotting::style::{FigureColumn, FigureShape};
    let fixture = GradientFixture::new(None);
    let steps = fixture.steps();
    let gradient = GradientProgressData {
        initial_point: fixture.initial.view(),
        steps: &steps,
        lower: fixture.lower.view(),
        upper: fixture.upper.view(),
        contour: None,
    };
    let path = array![[0.8, 0.8], [0.5, 0.6], [0.2, 0.3], [0.0, 0.1]];
    let (lower, upper) = (array![-1.0, -1.0], array![1.0, 1.0]);
    let objective = ObjectiveProgressData {
        path: path.view(),
        iterations: &[0, 1, 2, 3],
        objective: &[1.92, 0.77, 0.14, 0.02],
        lower: lower.view(),
        upper: upper.view(),
        populations: None,
        contours: &[],
    };
    for column in [FigureColumn::Full, FigureColumn::Single] {
        let figure = FigureOptions::with_shape(FigureShape::GoldenLandscape, column);
        let plots = [
            gradient_progress_svg(
                &gradient,
                None,
                &GradientProgressOptions::default(),
                &figure,
            ),
            objective_progress_svg(
                &objective,
                None,
                &ObjectiveProgressOptions::default(),
                &figure,
            ),
        ];
        for plot in plots {
            let (width, corners) = panel_corners(&plot.unwrap());
            assert_eq!(width, f64::from(figure.width));
            assert_eq!(corners.len(), 2);
            let ((x0, y0), (x1, y1)) = (corners[0], corners[1]);
            if column == FigureColumn::Full {
                assert_eq!((x0, x1, y0), (0.0, 320.0, y1));
            } else {
                assert_eq!((x0, x1), (0.0, 0.0));
                assert!(y1 > y0);
            }
        }
    }
}

/// The default six-variable objective view renders its static view and every frame at one size.
#[test]
fn six_variable_objective_frames_share_one_size() {
    let path = Array2::from_shape_fn((4, 6), |(row, _)| [0.8, 0.5, 0.2, 0.1][row]);
    let (lower, upper) = (Array1::from_elem(6, -1.0), Array1::from_elem(6, 1.0));
    let data = ObjectiveProgressData {
        path: path.view(),
        iterations: &[0, 1, 2, 3],
        objective: &[1.92, 0.77, 0.14, 0.02],
        lower: lower.view(),
        upper: upper.view(),
        populations: None,
        contours: &[],
    };
    let options = ObjectiveProgressOptions::default();
    let figure = FigureOptions::default();
    let size = root_size(&objective_progress_svg(&data, None, &options, &figure).unwrap());
    for frame in 0..4 {
        let plot = objective_progress_svg(&data, Some(frame), &options, &figure).unwrap();
        assert_eq!(root_size(&plot), size, "frame {frame}");
    }
}
