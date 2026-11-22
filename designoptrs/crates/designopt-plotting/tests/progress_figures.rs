//! Behavior of the optimization progress views: frames, revealed records, markers, and counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, DesignOptError,
    GradientProgressData, GradientProgressOptions, GradientStep, HistoryRenderer, LineSearchTrace,
    LineSearchTrial, ObjectiveProgressData, ObjectiveProgressOptions, POPULATION_MATRIX_VARIABLES,
    PlotOptions, PopulationFrame, PopulationProgressData, PopulationProgressOptions, SvgPlot,
    constraint_progress_svg, design_limits, gradient_progress_svg, line_search_progress_svg,
    objective_progress_pairs, objective_progress_svg, population_matrix_pairs,
    population_progress_svg,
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

    /// Return the nested panel documents of a composed figure.
    fn panels(&self) -> Vec<&Node> {
        self.children.iter().filter(|c| c.name == "svg").collect()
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

/// Owned arrays of a gradient fixture: start, then per step its start, end, gradient, and search
/// direction.
struct GradientFixture {
    initial: Array1<f64>,
    steps: Vec<[Array1<f64>; 4]>,
    lower: Array1<f64>,
    upper: Array1<f64>,
}

impl GradientFixture {
    /// Return three hand-written steps from the origin with ends `(1, 0)`, `(1, 1)`, `(2, 1)` and
    /// the given third coordinates, `search_direction = point - start`, `gradient = start - point`,
    /// and bounds `[-1, 3]` per variable.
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

/// Frame `k` of three two-variable steps counts `k + 6` records (two step designs and two arrows
/// in the local view, `k + 2` path designs in the whole space), shows final-design marks only in
/// the last frame, titles the iteration `k + 1`, and keeps the root size of the static view.
///
/// Regression: frames that reveal the whole path at once, show the final design early, or change
/// size.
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
    let plot = PlotOptions::default();
    let static_view = gradient_progress_svg(&data, None, &options, &plot).unwrap();
    assert_eq!(data.frame_count(), 3);
    for k in 0..3 {
        let frame = gradient_progress_svg(&data, Some(k), &options, &plot).unwrap();
        assert_eq!(frame.plotted, k + 6, "frame {k}");
        assert_eq!(frame.skipped, 0);
        let root = parse(&frame);
        assert_eq!(root.marks("final-design") > 0, k == 2, "frame {k}");
        assert!(root.all_text().contains(&format!("iteration {}", k + 1)));
        assert_eq!(root_size(&frame), root_size(&static_view));
    }
    assert!(gradient_progress_svg(&data, Some(3), &options, &plot).is_err());
}

/// The same steps with a third coordinate `0, 0.5, 1, 1.5` along the path and bounds `[-1, 3]^3`
/// give frames with the root size of the static view.
///
/// Regression: 3D frames whose fitted extent grows with the revealed path, which a slider or a GIF
/// cannot show.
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
    let plot = PlotOptions::default();
    let size = root_size(&gradient_progress_svg(&data, None, &options, &plot).unwrap());
    for k in 0..3 {
        let frame = gradient_progress_svg(&data, Some(k), &options, &plot).unwrap();
        assert_eq!(root_size(&frame), size, "frame {k}");
        assert_eq!(frame.plotted, k + 6, "frame {k}");
    }
}

/// One-variable and four-variable data are input errors.
///
/// Regression: a silent projection of a gradient that has no 2D or 3D meaning.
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
            &PlotOptions::default(),
        );
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{n}"
        );
    }
}

/// One step with a NaN gradient entry counts one skipped arrow and draws no gradient arrow.
///
/// Regression: a nonfinite derivative drawn as a zero arrow.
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
        &PlotOptions::default(),
    )
    .unwrap();
    assert_eq!(plot.skipped, 1);
    let root = parse(&plot);
    assert_eq!(root.group_count("gradient-arrow"), 0);
    assert_eq!(root.group_count("search-direction-arrow"), 1);
}

/// Every case of `G127-line-search-selection.json` gives the recorded selection kind, selected
/// trial, and phase categories (exact; the categories are read from the role classes of the
/// static view), and the recorded maximum step (absolute `1e-15`).
///
/// Regression: a rejected search shown as accepted, or a tiny rejected trial merged with the zero
/// no-motion step.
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
        let root =
            parse(&line_search_progress_svg(&trace, None, None, &PlotOptions::default()).unwrap());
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

/// Four trials (bracketing 0.5 and 1.0, sectioning 0.8 and 0.7), converged at 0.7: frame `j` has
/// `j + 1` markers in the trial and selected-step groups together, `j + 1` trial guides, and one
/// selected-step line.
///
/// Regression: frames that hide the end result or reveal future trials.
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
            line_search_progress_svg(&trace, None, Some(j), &PlotOptions::default()).unwrap();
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

/// Path `(0, 0)`, `(1, 1)`, `(1.5, 0.5)`, an infeasible record on row 1 (violation 0.5) and a
/// feasible one on row 2: each of the three panels of the static view has one infeasible cross and
/// one feasible circle, and the design panel has one latest-design marker.
///
/// Regression: feasibility shown by color only, or lost in a history panel.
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
        &PlotOptions::default(),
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
            &PlotOptions::default(),
        )
        .unwrap()
    });
    for frame in frames {
        assert_eq!(root_size(&frame), root_size(&plot));
    }
}

/// Every case of `G130-objective-progress-pairs.json` gives the recorded shown pairs and available
/// count, or an input error where DesignOptPy raises (exact). For the truncated case with an
/// algorithm, the title of the static view holds the recorded title.
///
/// Regression: omitted or reordered projections, or a hidden truncation.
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
                objective_progress_svg(&data, None, &options, &PlotOptions::default()).unwrap();
            let title = case["title"].as_str().unwrap();
            assert!(parse(&plot).all_text().contains(title), "{name}");
            assert!(title.contains(case["title_note"].as_str().unwrap()));
        }
    }
}

/// A one-panel budget of a 2000-variable design shows no pair and counts all 1,999,000 pairs; the
/// returned list keeps no storage for the hidden pairs. A dimension whose pair count exceeds
/// `usize` gives an input error.
///
/// Regression: pair selection that stores every pair before it applies `panel_budget`, so memory
/// grows with the square of the dimension even when only the objective history is drawn (for
/// `usize::MAX` variables the storage request itself fails).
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

/// A figure with more than 63 pairs is rejected from the pair counts alone, before the view reads
/// the data or stores a pair: without options, with a large `panel_budget`, with `selected_pairs`,
/// and with both. The design has 2^32 coordinates in zero-stride (broadcast) views, so it costs no
/// memory, while its 9,223,372,034,707,292,160 pairs could never be stored. Its bounds are
/// inverted on purpose: a view that read them before the bound check would report them instead.
///
/// Regression: the view stores every shown pair before it checks the bound of 63 pairs, so the
/// rejection of a large design without a small `panel_budget` costs memory that grows with the
/// square of the dimension (1,999,000 stored pairs for 2000 variables).
#[cfg(target_pointer_width = "64")]
#[test]
fn objective_progress_rejects_too_many_pairs_before_reading_or_storing_them() {
    let dimension = 1_usize << 32;
    let start = Array2::from_elem((1, 1), 0.5);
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
        match objective_progress_svg(&data, None, &options, &PlotOptions::default()) {
            Err(DesignOptError::InvalidInput(message)) => {
                assert!(message.contains(expected), "{message}")
            }
            other => panic!("expected the panel-bound error, got {other:?}"),
        }
    }
}

/// Limits that would leave the floating-point range give an input error, never infinite limits.
///
/// Regression: equal finite bounds at `f64::MAX` widened to an infinite upper limit inside `Ok`.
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

/// Every case of `G130-design-limits.json` gives the recorded display limits within relative
/// tolerance `1e-12`.
///
/// Regression: unbounded coordinates without finite display limits, or limits that differ from
/// DesignOptPy.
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

/// A three-variable path of four rows: frame `k` has `k + 1` recorded-design markers in each pair
/// panel, and one step arrow per pair panel from `k = 1` on, none for `k = 0`.
///
/// Regression: frames that show future designs, or an arrow before the first step.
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
    let plot = PlotOptions::default();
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

/// A wide positive objective history and a wide range of violations get logarithmic axes: the
/// centers of the three infeasible crosses of the objective panel (objective `1e3`, `1e2`, `10`) and
/// of the violation panel (violations `1e-2`, `1e-3`, `1e-4`, all above the tolerance `1e-6`) are
/// equally spaced in the vertical screen direction. The violation panel names its symmetric
/// logarithmic scale, and neither linear-axis note of sub-wave 2a remains.
///
/// Fixture: five rows `(0, 0)` to `(0.8, 0.4)` in `[-1, 1]^2`, iterations `0..=4`, objective `1e4,
/// 1e3, 1e2, 10, 1`, records on rows 1 to 4 with violations `1e-2, 1e-3, 1e-4, 0`; no background.
/// Spacing tolerance 0.05 px (on linear axes the spacings differ by a factor of about 10).
/// Regression: wide objective or violation histories drawn on linear axes, which hides late
/// progress and small infeasible violations.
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
        &PlotOptions::default(),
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
        assert!(equally_spaced(&centers, 0.05), "{centers:?}");
    }
    let text = root.all_text();
    assert!(text.contains("scale: linear up to") && text.contains("logarithmic above"));
    assert!(!text.contains("violations span more than two decades"));
    assert!(!text.contains("a linear axis compresses late progress"));
}

/// A violation whose symmetric logarithmic axis limit `30 max(top, tolerance)` leaves the
/// floating-point range is an input error, not an infinite limit.
///
/// Fixture: two rows, one record with violation `1e307`, tolerance `1e-6`.
/// Regression: an infinite axis limit passed to the drawing.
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
        &PlotOptions::default(),
    );
    let Err(DesignOptError::InvalidInput(message)) = result else {
        panic!("an infinite violation axis limit must be rejected");
    };
    assert_eq!(
        message,
        "the violation axis limit exceeds the floating-point range"
    );
}

/// The objective panel follows the DesignOptPy renderers: with `line`, the wide history `1000, 100,
/// 10, 1` gets a logarithmic axis, so its four recorded-design markers are equally spaced; with
/// `stem`, the `objective-history` group holds four vertical stems that end at the four markers,
/// which are not equally spaced (linear axis); with `semilogx`, the start row at iteration 0 has
/// no place, so `skipped` grows by one and the panel shows three markers.
///
/// Fixture: four rows in `[-1, 1]^2`, iterations `0..=3`, no background. Spacing and endpoint
/// tolerance 0.05 px.
/// Regression: a renderer choice that is ignored, or a start row drawn at a false place on a
/// logarithmic iteration axis.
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
        objective_progress_svg(&data, None, &options, &PlotOptions::default()).unwrap()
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
    /// Return four current and four next members of `dimension` variables in `[-1, 1]`, spread
    /// over the bounds, and the current members as the initial population.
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

/// Every case of `G129-population-matrix-pairs.json` gives the recorded `[across, up]` pairs in
/// panel order, `POPULATION_MATRIX_VARIABLES` equals the recorded matrix cap, and the SVG title of
/// the population view holds the recorded title note for the capped default case (8 variables)
/// and for the selection `[0, 3, 7]` of 8 variables.
///
/// Fixture: the cases of the file; for the titles, one generation of four members. Exact
/// comparison.
/// Regression: a matrix that swaps axes, repeats panels, or hides that it leaves variables out.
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
            let plot =
                population_progress_svg(&data, Some(0), &options, &PlotOptions::default()).unwrap();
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

/// Three variables and one generation of four current and four next members give the three
/// panels of the lower triangle, each with four markers in its `current-population` group and
/// four in its `next-population` group, and 24 drawn members in total.
///
/// Fixture: members spread over `[-1, 1]^3`, the next population at 0.6 of the current one.
/// Regression: lost, swapped, or repeated populations.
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
        &PlotOptions::default(),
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

/// A selection of 12 variables needs 66 panels, more than a figure holds: the view returns the
/// panel-bound error before it reads the data, so a population of the wrong width does not change
/// the error.
///
/// Fixture: 12 bounds and a generation whose populations have 3 columns (inconsistent data).
/// Regression: an oversized figure, or a bound that is checked only after work that grows with the
/// selection.
#[test]
fn population_progress_rejects_selection_beyond_the_panel_bound() {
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
        population_progress_svg(&data, None, &options, &PlotOptions::default())
    else {
        panic!("12 variables must be rejected");
    };
    assert_eq!(
        message,
        "population matrix of 12 variables needs 66 panels; select at most 11 variables"
    );
}
