//! Population stage views: geometry, pair selection, static zoom, frames, and input errors,
//! against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{
    DesignOptError, PlotOptions, PopulationStage, PopulationStageHistory, PopulationStageOptions,
    PopulationStageRecord, StagePanel, population_stage_data, population_stage_svg,
};
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::path::Path;

/// Read one reference vector of this crate.
fn vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return a JSON number.
fn number(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

/// Return a JSON matrix as an array.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| row.as_array().expect("row").iter().map(number).collect())
        .collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.concat()).expect("rectangular")
}

/// Return a JSON list of Booleans.
fn flags(value: &Value) -> Vec<bool> {
    value
        .as_array()
        .expect("flags")
        .iter()
        .map(|v| v.as_bool().expect("flag"))
        .collect()
}

/// Return a JSON list of index rows of width `N`.
fn indices<const N: usize>(value: &Value) -> Vec<[usize; N]> {
    value
        .as_array()
        .expect("index rows")
        .iter()
        .map(|row| std::array::from_fn(|i| row[i].as_u64().expect("index") as usize))
        .collect()
}

/// Owned arrays of one record, read from a vector.
struct OwnedRecord {
    stage: PopulationStage,
    iteration: usize,
    starting: Array2<f64>,
    first: Array2<f64>,
    second: Array2<f64>,
    third: Array2<f64>,
    global: Option<Array1<f64>>,
    donors: Vec<[usize; 3]>,
    parents: Vec<[usize; 2]>,
    masks: [Vec<bool>; 3],
}

impl OwnedRecord {
    /// Read the record fields of a vector for `stage`.
    fn read(stage: PopulationStage, value: &Value) -> Self {
        let empty = Array2::zeros((0, 0));
        let mut record = Self {
            stage,
            iteration: value["iteration"].as_u64().expect("iteration") as usize,
            starting: matrix(&value["starting_population"]),
            first: empty.clone(),
            second: empty.clone(),
            third: empty,
            global: None,
            donors: Vec::new(),
            parents: Vec::new(),
            masks: [Vec::new(), Vec::new(), Vec::new()],
        };
        match stage {
            PopulationStage::DifferentialEvolution => {
                record.donors = indices(&value["donor_indices"]);
                record.first = matrix(&value["donor_vectors"]);
                record.second = matrix(&value["trial_vectors"]);
                record.masks[0] = flags(&value["accepted"]);
            }
            PopulationStage::GeneticAlgorithm => {
                record.parents = indices(&value["parent_indices"]);
                record.first = matrix(&value["offspring"]);
                record.second = matrix(&value["mutated"]);
                record.masks = [
                    flags(&value["crossover_is_offspring"]),
                    flags(&value["mutation_is_mutated"]),
                    flags(&value["survivor_is_new"]),
                ];
            }
            PopulationStage::ParticleSwarm => {
                record.first = matrix(&value["population"]);
                record.second = matrix(&value["velocities"]);
                record.third = matrix(&value["starting_personal_best_positions"]);
                record.global = Some(
                    value["starting_global_best_position"]
                        .as_array()
                        .expect("global best")
                        .iter()
                        .map(number)
                        .collect(),
                );
            }
        }
        record
    }

    /// Borrow the record for a history.
    fn view(&self) -> PopulationStageRecord<'_> {
        match self.stage {
            PopulationStage::DifferentialEvolution => {
                PopulationStageRecord::DifferentialEvolution {
                    iteration: self.iteration,
                    starting_population: self.starting.view(),
                    donor_indices: &self.donors,
                    donor_vectors: self.first.view(),
                    trial_vectors: self.second.view(),
                    accepted: &self.masks[0],
                }
            }
            PopulationStage::GeneticAlgorithm => PopulationStageRecord::GeneticAlgorithm {
                iteration: self.iteration,
                starting_population: self.starting.view(),
                parent_indices: &self.parents,
                offspring: self.first.view(),
                mutated: self.second.view(),
                crossover_is_offspring: &self.masks[0],
                mutation_is_mutated: &self.masks[1],
                survivor_is_new: &self.masks[2],
            },
            PopulationStage::ParticleSwarm => PopulationStageRecord::ParticleSwarm {
                iteration: self.iteration,
                starting_population: self.starting.view(),
                population: self.first.view(),
                velocities: self.second.view(),
                starting_personal_best_positions: self.third.view(),
                starting_global_best_position: self.global.as_ref().map(|g| g.view()),
            },
        }
    }
}

/// Assert that projected points agree with a JSON list within `1e-12`.
fn assert_points(actual: &[[f64; 2]], expected: &Value, what: &str) {
    let expected = expected.as_array().expect("points");
    assert_eq!(actual.len(), expected.len(), "{what}: point count");
    for (a, e) in actual.iter().zip(expected) {
        for axis in 0..2 {
            assert!(
                (a[axis] - number(&e[axis])).abs() <= 1e-12,
                "{what}: {a:?} differs from {e}"
            );
        }
    }
}

/// Compare one panel with its DesignOptPy counterpart.
fn assert_panel(panel: &StagePanel, expected: &Value, name: &str) {
    let what = format!("{name}, cell {}", panel.cell);
    assert_eq!(
        panel.heading.as_deref(),
        expected["heading"].as_str(),
        "{what}: heading"
    );
    let layers = expected["layers"].as_array().expect("layers");
    assert_eq!(panel.layers.len(), layers.len(), "{what}: layer count");
    for (layer, e) in panel.layers.iter().zip(layers) {
        assert_eq!(layer.role, e["role"].as_str().expect("role"), "{what}");
        assert_points(
            &layer.points,
            &e["points"],
            &format!("{what}, {}", layer.role),
        );
    }
    let connectors = expected["connectors"].as_array().expect("connectors");
    assert_eq!(
        panel.connectors.len(),
        connectors.len(),
        "{what}: connectors"
    );
    for (set, e) in panel.connectors.iter().zip(connectors) {
        assert_eq!(set.role, e["role"].as_str().expect("role"), "{what}");
        assert_eq!(set.dashed, e["dashed"].as_bool().expect("dashed"), "{what}");
        let lines = e["polylines"].as_array().expect("polylines");
        assert_eq!(set.polylines.len(), lines.len(), "{what}: {}", set.role);
        for (line, l) in set.polylines.iter().zip(lines) {
            assert_points(line, l, &format!("{what}, {}", set.role));
        }
    }
    let arrows: Vec<[f64; 2]> = panel
        .arrows
        .iter()
        .flat_map(|set| set.arrows.iter().flatten().copied())
        .collect();
    let expected_arrows: Vec<Value> = expected["arrows"]
        .as_array()
        .expect("arrows")
        .iter()
        .flat_map(|a| a.as_array().expect("arrow").clone())
        .collect();
    assert_points(
        &arrows,
        &Value::Array(expected_arrows),
        &format!("{what}, arrows"),
    );
    match (&panel.highlight.step, &expected["step"]) {
        (None, Value::Null) => {}
        (Some(step), e) => assert_points(step, e, &format!("{what}, step")),
        (None, e) => panic!("{what}: missing step {e}"),
    }
    let links = expected["highlight"]["links"].as_array().expect("links");
    assert_eq!(panel.highlight.links.len(), links.len(), "{what}: links");
    for (line, l) in panel.highlight.links.iter().zip(links) {
        assert_points(line, l, &format!("{what}, link"));
    }
    let rings = expected["highlight"]["rings"].as_array().expect("rings");
    assert_eq!(panel.highlight.rings.len(), rings.len(), "{what}: rings");
    for (ring, e) in panel.highlight.rings.iter().zip(rings) {
        assert_eq!(
            ring.role.as_str(),
            e["role"].as_str().expect("role"),
            "{what}"
        );
        assert_eq!(
            ring.name.as_deref(),
            e["name"].as_str(),
            "{what}: ring name"
        );
        assert_points(
            &[ring.point],
            &Value::Array(vec![e["point"].clone()]),
            &what,
        );
    }
    match (&panel.stack_note, &expected["stack_note"]) {
        (None, Value::Null) => {}
        (Some(note), e) if !e.is_null() => {
            assert_eq!(note.text, e["text"].as_str().expect("text"), "{what}");
            assert_points(&[note.at], &Value::Array(vec![e["at"].clone()]), &what);
        }
        (note, e) => panic!("{what}: stack note {note:?} differs from {e}"),
    }
    let legend: Vec<(String, bool)> = panel
        .legend
        .iter()
        .map(|entry| (entry.text.clone(), entry.present))
        .collect();
    let expected_legend: Vec<(String, bool)> = expected["legend"]
        .as_array()
        .expect("legend")
        .iter()
        .map(|e| {
            (
                e["text"].as_str().expect("text").to_string(),
                e["present"].as_bool().expect("present"),
            )
        })
        .collect();
    assert_eq!(legend, expected_legend, "{what}: legend");
}

/// Options with the plain names of the vectors.
fn named(d: usize) -> PopulationStageOptions {
    PopulationStageOptions {
        variable_names: (1..=d).map(|i| format!("x{i}")).collect(),
        ..PopulationStageOptions::default()
    }
}

/// Frame 0 of each stage view has the layers, connectors, arrows, highlight rings and names,
/// stack notes, legends with survivor counts, and title lines of DesignOptPy.
///
/// Fixture: `G101-differential-evolution-stage.json` (six members, three of them on one point,
/// two accepted trials), `G101-genetic-algorithm-stage.json` (three couples, one without
/// crossover, two mutated rows), and `G101-particle-swarm-stage.json` (six particles). Points
/// compare with absolute tolerance `1e-12`; roles, names, legend texts, and title lines exactly.
///
/// Regression: swapped donors, trials, offspring, or survivors, a wrong traced decision, or ring
/// names, counts, or titles that differ from DesignOptPy.
#[test]
fn stage_geometry_matches_the_reference_vectors() {
    for (file, stage) in [
        (
            "G101-differential-evolution-stage.json",
            PopulationStage::DifferentialEvolution,
        ),
        (
            "G101-genetic-algorithm-stage.json",
            PopulationStage::GeneticAlgorithm,
        ),
        (
            "G101-particle-swarm-stage.json",
            PopulationStage::ParticleSwarm,
        ),
    ] {
        let case = vector(file);
        let lower: Array1<f64> = case["lower"]
            .as_array()
            .expect("lower")
            .iter()
            .map(number)
            .collect();
        let upper: Array1<f64> = case["upper"]
            .as_array()
            .expect("upper")
            .iter()
            .map(number)
            .collect();
        let initial = matrix(&case["initial_population"]);
        let record = OwnedRecord::read(stage, &case["record"]);
        let history = PopulationStageHistory {
            lower: lower.view(),
            upper: upper.view(),
            initial_population: Some(initial.view()),
            final_population: None,
            records: vec![record.view()],
        };
        let data = population_stage_data(&history, Some(0), None, &named(2)).unwrap();
        assert_eq!(data.stage, stage);
        let expected = &case["expected"];
        let title: Vec<&str> = expected["title"]
            .as_array()
            .expect("title")
            .iter()
            .map(|t| t.as_str().expect("line"))
            .collect();
        assert_eq!(data.title, title, "{file}: title");
        let panels = expected["panels"].as_array().expect("panels");
        for (panel, e) in data.panels.iter().zip(panels) {
            assert_panel(panel, e, file);
        }
        assert_eq!(data.panels.len(), panels.len(), "{file}: first-row panels");
    }
}

/// Build the six-member record of the test fixture of DesignOptPy for the pair vector: only the
/// member count and the iteration enter the checked texts.
fn six_member_history(
    stage: PopulationStage,
    d: usize,
) -> (Array1<f64>, Array1<f64>, Vec<OwnedRecord>) {
    let column = [0.8, 0.4, 0.6, -0.4, -0.6, -0.8];
    let previous = Array2::from_shape_fn((6, d), |(r, _)| column[r]);
    let population = previous.mapv(|v| v / 2.0);
    let mask = vec![true, false, true, false, true, false];
    let mut record = OwnedRecord {
        stage,
        iteration: 1,
        starting: previous.clone(),
        first: previous.mapv(|v| 0.75 * v),
        second: population.clone(),
        third: previous.clone(),
        global: Some(previous.row(1).to_owned()),
        donors: vec![
            [1, 2, 3],
            [2, 3, 4],
            [3, 4, 5],
            [4, 5, 0],
            [5, 0, 1],
            [0, 1, 2],
        ],
        parents: vec![[0, 1], [2, 3], [4, 5]],
        masks: [mask.clone(), mask.clone(), mask],
    };
    if stage == PopulationStage::ParticleSwarm {
        record.second = &population - &previous;
        record.first = population;
    }
    (
        Array1::from_elem(d, -1.0),
        Array1::from_elem(d, 1.0),
        vec![record],
    )
}

/// The pair selection, panel grid, and first title line follow DesignOptPy, or the selection is
/// an input error.
///
/// Fixture: `G102-stage-pair-resolution.json`: default pairs of two and four variables (first 3
/// of 6), one selected pair (two-by-two grid), a reversed and a second selected pair, the
/// particle-swarm default (first 9 of 10 in a three-by-three grid), one given row, and the error
/// cases (a grid too small, equal coordinates, an empty selection, grid sizes for differential
/// evolution). Exact.
///
/// Regression: a different default cap, orientation, two-by-two rule, or grid rule than
/// DesignOptPy.
#[test]
fn pair_selection_matches_the_reference_vector() {
    for case in vector("G102-stage-pair-resolution.json")["cases"]
        .as_array()
        .expect("cases")
    {
        let stage = PopulationStage::from_name(case["stage"].as_str().expect("stage")).unwrap();
        let d = case["dimension"].as_u64().expect("dimension") as usize;
        let (lower, upper, records) = six_member_history(stage, d);
        let history = PopulationStageHistory {
            lower: lower.view(),
            upper: upper.view(),
            initial_population: Some(records[0].starting.view()),
            final_population: None,
            records: records.iter().map(OwnedRecord::view).collect(),
        };
        let size = |key: &str| case[key].as_u64().map(|v| v as usize);
        let options = PopulationStageOptions {
            number_of_rows: size("number_of_rows"),
            number_of_columns: size("number_of_columns"),
            selected_pairs: case["selected_pairs"]
                .as_array()
                .map(|_| indices(&case["selected_pairs"])),
            ..named(d)
        };
        let result = population_stage_data(&history, Some(0), None, &options);
        if case.get("error").is_some() {
            assert!(
                matches!(result, Err(DesignOptError::InvalidInput(_))),
                "{case}: expected an input error"
            );
            continue;
        }
        let data = result.unwrap();
        assert_eq!(data.pairs, indices::<2>(&case["pairs"]), "{case}");
        let grid: Vec<usize> = case["grid"]
            .as_array()
            .expect("grid")
            .iter()
            .map(|v| v.as_u64().expect("size") as usize)
            .collect();
        assert_eq!(data.grid.to_vec(), grid, "{case}");
        assert_eq!(
            data.title[0],
            case["first_title_line"].as_str().expect("title"),
            "{case}"
        );
    }
}

/// Return the width and height attributes of an SVG document.
fn svg_size(svg: &str) -> (String, String) {
    let attribute = |name: &str| {
        svg.split_once(&format!(" {name}=\""))
            .and_then(|(_, tail)| tail.split_once('"'))
            .map(|(value, _)| value.to_string())
            .expect("attribute")
    };
    (attribute("width"), attribute("height"))
}

/// The static view zooms a converged population as DesignOptPy does; animation frames keep the
/// bound limits and one figure size.
///
/// Fixture: `G101-static-zoom.json`: a converged differential-evolution population of 20 members
/// with one outlying trial (both variables zoom with one common half-width; two markers outside),
/// a population converged in `x1` only (no zoom, because the panels have one screen scale), a
/// population collapsed below `1e-5` of the range (no zoom), and spans that differ by more than
/// four (no common scale; `x1` zooms alone). Limits compare with absolute tolerance `1e-12`;
/// counts and the zoom line exactly. Then two frames of the first case, with different survivor
/// counts and traced targets, draw SVG documents of one width and height.
///
/// Regression: a zoom in animation frames, no zoom in the static view, a zoom that ignores the
/// equal-scaling rule, or frames whose size depends on their record.
#[test]
fn static_view_zooms_a_converged_population_and_frames_keep_the_bounds() {
    let cases = vector("G101-static-zoom.json");
    for case in cases["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let lower: Array1<f64> = case["lower"]
            .as_array()
            .expect("lower")
            .iter()
            .map(number)
            .collect();
        let upper: Array1<f64> = case["upper"]
            .as_array()
            .expect("upper")
            .iter()
            .map(number)
            .collect();
        let initial = matrix(&case["initial_population"]);
        let record = OwnedRecord::read(PopulationStage::DifferentialEvolution, &case["record"]);
        let history = PopulationStageHistory {
            lower: lower.view(),
            upper: upper.view(),
            initial_population: Some(initial.view()),
            final_population: None,
            records: vec![record.view()],
        };
        let data = population_stage_data(&history, None, None, &named(2)).unwrap();
        let limit = |key: &str| (number(&case[key][0]), number(&case[key][1]));
        for panel in &data.panels {
            for (actual, expected) in [
                (panel.x_limits, limit("x_limits")),
                (panel.y_limits, limit("y_limits")),
            ] {
                assert!(
                    (actual.0 - expected.0).abs() <= 1e-12
                        && (actual.1 - expected.1).abs() <= 1e-12,
                    "{name}: limits {actual:?} differ from {expected:?}"
                );
            }
        }
        assert_eq!(
            data.outside_markers as u64,
            case["outside_markers"].as_u64().expect("count"),
            "{name}"
        );
        let zoom_line = data.title.iter().find(|l| l.starts_with("axes zoomed"));
        assert_eq!(
            zoom_line.map(String::as_str),
            case["zoom_line"].as_str(),
            "{name}"
        );
        // A frame keeps the bounds, widened by 3 % of each span.
        let frame = population_stage_data(&history, Some(0), None, &named(2)).unwrap();
        for panel in &frame.panels {
            let [a, b] = panel.pair;
            for (actual, v) in [(panel.x_limits, a), (panel.y_limits, b)] {
                let span = upper[v] - lower[v];
                assert_eq!(actual, (lower[v] - 0.03 * span, upper[v] + 0.03 * span));
            }
            assert!(panel.outside.is_empty());
        }
        assert!(frame.zoomed_variables.is_empty() && frame.outside_markers == 0);
    }
    // Two frames with different counts, traced targets, and stack notes have one size.
    let case = &cases["cases"][0];
    let lower = Array1::from_elem(2, -1.0);
    let upper = Array1::from_elem(2, 1.0);
    let first = OwnedRecord::read(PopulationStage::DifferentialEvolution, &case["record"]);
    let mut second = OwnedRecord::read(PopulationStage::DifferentialEvolution, &case["record"]);
    second.iteration = 12;
    second.masks[0] = vec![false; second.masks[0].len()];
    second.masks[0][19] = true;
    let history = PopulationStageHistory {
        lower: lower.view(),
        upper: upper.view(),
        initial_population: None,
        final_population: None,
        records: vec![first.view(), second.view()],
    };
    let plot = PlotOptions {
        width: 330,
        height: 300,
        ..PlotOptions::default()
    };
    let sizes: Vec<(String, String)> = (0..history.frame_count())
        .map(|k| {
            svg_size(
                &population_stage_svg(&history, Some(k), None, &named(2), &plot)
                    .unwrap()
                    .svg,
            )
        })
        .collect();
    assert_eq!(sizes[0], sizes[1]);
}

/// A legend entry without a marker keeps its slot, faded, in an animation frame and leaves the
/// static view; the global best is optional before any finite observation.
///
/// Fixture: the six-member particle-swarm record of the pair test without a global best position.
///
/// Regression: legend entries that move between frames, an absent entry listed in the static
/// view, a missing faded-entry note, or a pull drawn to a global best that does not exist.
#[test]
fn absent_legend_entries_fade_in_frames_and_leave_the_static_view() {
    let (lower, upper, mut swarm) = six_member_history(PopulationStage::ParticleSwarm, 2);
    swarm[0].global = None;
    let history = history_of(&lower, &upper, vec![swarm[0].view()]);
    let options = PopulationStageOptions::default();
    let entry = |data: &designopt_plotting::PopulationStageData| {
        data.panels[0]
            .legend
            .iter()
            .find(|e| e.text == "global best position")
            .map(|e| e.present)
    };
    let frame = population_stage_data(&history, Some(0), None, &options).unwrap();
    assert_eq!(entry(&frame), Some(false));
    assert_eq!(frame.panels[0].legend.len(), 9);
    assert_eq!(frame.panels[0].highlight.links.len(), 1);
    let still = population_stage_data(&history, None, None, &options).unwrap();
    assert_eq!(entry(&still), None);
    assert_eq!(still.panels[0].legend.len(), 8);
    let plot = PlotOptions::default();
    let faded = population_stage_svg(&history, Some(0), None, &options, &plot).unwrap();
    assert!(
        faded
            .svg
            .contains("faded legend entries: not drawn in this frame")
    );
    let drawn = population_stage_svg(&history, None, None, &options, &plot).unwrap();
    assert!(!drawn.svg.contains("faded legend entries"));
}

/// Return a history of `records` within the bounds, without retained populations.
fn history_of<'a>(
    lower: &'a Array1<f64>,
    upper: &'a Array1<f64>,
    records: Vec<PopulationStageRecord<'a>>,
) -> PopulationStageHistory<'a> {
    PopulationStageHistory {
        lower: lower.view(),
        upper: upper.view(),
        initial_population: None,
        final_population: None,
        records,
    }
}

/// Invalid histories, options, and frame indices are input errors before any drawing.
///
/// Fixture: the six-member differential-evolution and particle-swarm records of the pair test,
/// changed one input at a time: a genetic-algorithm record mixed in, a short acceptance mask, an
/// out-of-range donor index, one-variable bounds, grid sizes for differential evolution, a
/// particle-swarm grid too small for its pairs, a frame index past the last record, and more
/// design markers than `plot.max_points`.
///
/// Regression: a panic or a misdrawn figure instead of an input error.
#[test]
fn invalid_stage_inputs_are_rejected_before_drawing() {
    let (lower, upper, mut records) = six_member_history(PopulationStage::DifferentialEvolution, 3);
    let (_, _, genetic) = six_member_history(PopulationStage::GeneticAlgorithm, 3);
    let (_, _, swarm) = six_member_history(PopulationStage::ParticleSwarm, 3);
    let plot = PlotOptions::default();
    let options = PopulationStageOptions::default();
    let invalid = |history: &PopulationStageHistory<'_>,
                   frame: Option<usize>,
                   options: &PopulationStageOptions,
                   plot: &PlotOptions| {
        matches!(
            population_stage_svg(history, frame, None, options, plot),
            Err(DesignOptError::InvalidInput(_))
        )
    };
    // The valid history draws.
    assert!(
        population_stage_svg(
            &history_of(&lower, &upper, vec![records[0].view()]),
            None,
            None,
            &options,
            &plot
        )
        .is_ok()
    );
    assert!(invalid(
        &history_of(&lower, &upper, vec![records[0].view(), genetic[0].view()]),
        None,
        &options,
        &plot
    ));
    assert!(invalid(
        &history_of(&lower, &upper, vec![records[0].view()]),
        Some(1),
        &options,
        &plot
    ));
    let sizes = PopulationStageOptions {
        number_of_rows: Some(1),
        ..PopulationStageOptions::default()
    };
    assert!(invalid(
        &history_of(&lower, &upper, vec![records[0].view()]),
        None,
        &sizes,
        &plot
    ));
    let small = PopulationStageOptions {
        number_of_rows: Some(1),
        number_of_columns: Some(2),
        ..PopulationStageOptions::default()
    };
    assert!(invalid(
        &history_of(&lower, &upper, vec![swarm[0].view()]),
        None,
        &small,
        &plot
    ));
    let budget = PlotOptions {
        max_points: 20,
        ..PlotOptions::default()
    };
    assert!(invalid(
        &history_of(&lower, &upper, vec![records[0].view()]),
        None,
        &options,
        &budget
    ));
    let one = Array1::from_elem(1, 0.0);
    let narrow = PopulationStageHistory {
        lower: one.view(),
        upper: one.view(),
        initial_population: None,
        final_population: None,
        records: vec![records[0].view()],
    };
    assert!(invalid(&narrow, None, &options, &plot));
    records[0].masks[0].pop();
    assert!(invalid(
        &history_of(&lower, &upper, vec![records[0].view()]),
        None,
        &options,
        &plot
    ));
    records[0].masks[0].push(false);
    records[0].donors[2] = [1, 2, 6];
    assert!(invalid(
        &history_of(&lower, &upper, vec![records[0].view()]),
        None,
        &options,
        &plot
    ));
}
