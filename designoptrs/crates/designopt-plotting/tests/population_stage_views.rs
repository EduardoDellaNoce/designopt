//! Population stage views: geometry, pair selection, static zoom, frames, and input errors,
//! against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::style::{FigureColumn, FigureShape};
use designopt_plotting::{
    DesignOptError, FigureOptions, PopulationStage, PopulationStageHistory, PopulationStageOptions,
    PopulationStageRecord, StagePanel, population_stage_data, population_stage_svg,
};
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::path::Path;

#[path = "support/svg_elements.rs"]
mod svg_elements;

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
                    donor_indices: ndarray::ArrayView2::from_shape(
                        (self.donors.len(), 3),
                        self.donors.as_flattened(),
                    )
                    .unwrap(),
                    strategy_indices: None,
                    starting_best_index: None,
                    donor_coordinates: None,
                    forced_coordinates: None,
                    adaptation: None,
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

/// Frame 0 of each stage view matches the DesignOptPy geometry, names, legends, and titles.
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

/// Build the six-member DesignOptPy fixture record; only its size and iteration enter the texts.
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

/// Pair selection, panel grid, and the first title line follow DesignOptPy or give an input error.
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

/// The static view zooms a converged population as DesignOptPy does; frames keep bounds and size.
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
        let limits = case["panel_limits"].as_array().expect("panel limits");
        assert_eq!(data.panels.len(), limits.len(), "{name}: panels");
        for (panel, expected) in data.panels.iter().zip(limits) {
            let limit = |axis: usize| (number(&expected[axis][0]), number(&expected[axis][1]));
            for (actual, expected) in [(panel.x_limits, limit(0)), (panel.y_limits, limit(1))] {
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
        let zoom_line = data.notes.iter().find(|l| l.contains("axes zoomed"));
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
    let plot = FigureOptions {
        width: 330,
        height: 300,
        ..FigureOptions::default()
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

/// A stack count without a free position in a static view moves to a footnote line (issue 156),
/// also when it shares its label with a ring name.
#[test]
fn crowded_stack_count_moves_to_a_footnote() {
    // An n x n grid of members covers every panel, and more members stack at one point: near the
    // center, or at member 0, the highlighted target, where the count joins the ring name.
    for (n, extra, at) in [(15, 30, [0.02, 0.03]), (25, 100, [-1.0, -1.0])] {
        let mut rows: Vec<[f64; 2]> = (0..n * n)
            .map(|k| {
                let step = |i: usize| -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                [step(k % n), step(k / n)]
            })
            .collect();
        rows.extend(std::iter::repeat_n(at, extra));
        let n = rows.len();
        let population = Array2::from_shape_fn((n, 2), |(r, c)| rows[r][c]);
        let record = OwnedRecord {
            stage: PopulationStage::DifferentialEvolution,
            iteration: 1,
            starting: population.clone(),
            first: population.clone(),
            second: population.clone(),
            third: Array2::zeros((0, 0)),
            global: None,
            donors: (0..n)
                .map(|i| [(i + 1) % n, (i + 2) % n, (i + 3) % n])
                .collect(),
            parents: Vec::new(),
            masks: [vec![false; n], Vec::new(), Vec::new()],
        };
        let (lower, upper) = (Array1::from_elem(2, -1.0), Array1::from_elem(2, 1.0));
        let history = history_of(&lower, &upper, vec![record.view()]);
        let data = population_stage_data(&history, None, None, &named(2)).unwrap();
        let counted = data
            .panels
            .iter()
            .filter(|p| p.stack_note.is_some())
            .count();
        assert!(counted > 0, "the fixture has no stack");
        let svg = population_stage_svg(&history, None, None, &named(2), &FigureOptions::default())
            .unwrap()
            .svg;
        let moved = svg.matches(">stack at (").count();
        assert!(moved > 0, "{n} members: no stack count moved to a footnote");
        let drawn = svg.matches("class=\"stack-note\"").count() + svg.matches(" here<").count();
        assert_eq!(moved + drawn, counted, "{n} members");
    }
}

/// A grid of square panels that is taller than its shape fits its columns to the panels and
/// centers them, so no wide empty strip separates the columns.
#[test]
fn stage_grid_columns_fit_their_square_panels() {
    let plot = FigureOptions {
        width: 1280,
        height: 906,
        ..FigureOptions::default()
    };
    assert_columns_fit_their_panels(&plot);
}

/// A particle-swarm legend wider than the square panels widens the outer margins, not the columns.
#[test]
fn swarm_legend_wider_than_the_panels_widens_the_outer_margins() {
    assert_columns_fit_their_panels(&FigureOptions::default());
}

/// A narrow 3-D or 4-D particle-swarm view renders when no figure shape keeps the 200-pixel cells.
#[test]
fn narrow_swarm_views_render_without_a_reachable_shape() {
    let plot = FigureOptions {
        width: 340,
        ..FigureOptions::default()
    };
    for d in [3, 4] {
        let (lower, upper, swarm) = six_member_history(PopulationStage::ParticleSwarm, d);
        let history = history_of(&lower, &upper, vec![swarm[0].view()]);
        for frame in [None, Some(0)] {
            population_stage_svg(&history, frame, None, &named(d), &plot)
                .unwrap_or_else(|e| panic!("{d}-D, frame {frame:?}: {e}"));
        }
    }
}

/// Stage views keep the axes width of their panels: a 4-D particle-swarm view under the height
/// cap and 2-D genetic-algorithm and differential-evolution views in low single-column shapes.
#[test]
fn stage_views_keep_the_axes_width_of_their_panels() {
    use FigureColumn::{Full, Single};
    use FigureShape::{GoldenLandscape, IsoLandscape, IsoPortrait};
    use PopulationStage::{DifferentialEvolution, GeneticAlgorithm, ParticleSwarm};
    let cases = [
        (ParticleSwarm, 4, IsoPortrait, Full),
        (ParticleSwarm, 4, IsoPortrait, Single),
        (GeneticAlgorithm, 2, GoldenLandscape, Single),
        (GeneticAlgorithm, 2, IsoLandscape, Single),
        (DifferentialEvolution, 2, GoldenLandscape, Single),
        (DifferentialEvolution, 2, IsoLandscape, Single),
    ];
    for (stage, d, shape, column) in cases {
        let (lower, upper, record) = six_member_history(stage, d);
        let history = history_of(&lower, &upper, vec![record[0].view()]);
        let plot = FigureOptions::with_shape(shape, column);
        for frame in [None, Some(0)] {
            population_stage_svg(&history, frame, None, &named(d), &plot)
                .unwrap_or_else(|e| panic!("{stage:?} {shape:?} {column:?}, frame {frame:?}: {e}"));
        }
    }
}

/// Each stage view at the single-column width renders its four panels in two columns.
#[test]
fn single_column_stage_views_render_in_two_columns() {
    let plot = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Single);
    for stage in [
        PopulationStage::GeneticAlgorithm,
        PopulationStage::DifferentialEvolution,
        PopulationStage::ParticleSwarm,
    ] {
        let (lower, upper, record) = six_member_history(stage, 2);
        let history = history_of(&lower, &upper, vec![record[0].view()]);
        for frame in [None, Some(0)] {
            let svg = population_stage_svg(&history, frame, None, &named(2), &plot)
                .unwrap_or_else(|e| panic!("{stage:?}, frame {frame:?}: {e}"));
            let (width, height) = svg_size(&svg.svg);
            let (width, height): (f64, f64) = (width.parse().unwrap(), height.parse().unwrap());
            // One column of four square panels with their headings would be taller.
            assert!(height < 4.0 * width, "{stage:?}: {width} x {height}");
        }
    }
}

/// Check that the 3 by 2 particle-swarm stage grid in `plot` has adjacent columns, equal outer
/// margins, and only the frame margin right of each data area.
fn assert_columns_fit_their_panels(plot: &FigureOptions) {
    let (lower, upper, swarm) = six_member_history(PopulationStage::ParticleSwarm, 4);
    let history = history_of(&lower, &upper, vec![swarm[0].view()]);
    let svg = population_stage_svg(&history, None, None, &named(4), plot)
        .unwrap()
        .svg;
    let elements = svg_elements::elements(&svg);
    // Each panel is a nested `svg`; its data area is the rectangle of its `…-data` clip path.
    let panels: Vec<[f64; 4]> = elements
        .iter()
        .enumerate()
        .filter(|(_, e)| e.name == "clipPath" && e.attributes["id"].ends_with("-data"))
        .map(|(i, _)| {
            let rect = elements
                .iter()
                .find(|e| e.parent == Some(i) && e.name == "rect")
                .expect("data rectangle");
            let mut panel = elements[i].parent;
            while let Some(k) = panel.filter(|&k| elements[k].name != "svg") {
                panel = elements[k].parent;
            }
            let panel = &elements[panel.expect("panel")];
            [
                panel.number("x"),
                panel.number("width"),
                rect.number("x"),
                rect.number("width"),
            ]
        })
        .collect();
    assert_eq!(panels.len(), 6, "a 3 by 2 grid");
    for [_, width, left, data_width] in &panels {
        let spare = width - left - data_width;
        // The right margin of a frame is 24 pixels; tick labels can add a few more.
        assert!(spare < 32.0, "{spare} pixels right of a data area");
    }
    // Panels fill the grid row by row: panel 0 is in the left column, panel 1 in the right.
    let ([x0, w0, ..], [x1, w1, ..]) = (panels[0], panels[1]);
    assert!((x1 - x0 - w0).abs() < 1.0, "columns at {x0} and {x1}");
    let right = elements[0].number("width") - x1 - w1;
    assert!((x0 - right).abs() < 1.0, "outer margins {x0} and {right}");
}

/// Absent legend entries fade in frames and leave the static view; the global best is optional.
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
    let plot = FigureOptions::default();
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

/// A thinned SaDE history keeps its active sources, difference pairs, and frame geometry.
#[test]
fn adaptive_differential_stages_trace_each_strategy() {
    use designopt_core::DesignBox;
    use designopt_plotting::DifferentialStageAdaptation;
    use designopt_point::population::{
        DifferentialEvolutionControl, DifferentialEvolutionOptions, PopulationDetails,
        PopulationOptions, differential_evolution,
    };
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let lower = Array1::from_elem(2, -2.0);
    let upper = Array1::from_elem(2, 2.0);
    let bounds = DesignBox::new(lower.clone(), upper.clone()).unwrap();
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 12,
            max_iterations: 40,
            population_tolerance: None,
            ..Default::default()
        },
        control: DifferentialEvolutionControl::Sade,
        retain_adaptation: true,
        ..Default::default()
    };
    let run = differential_evolution(
        &mut |x: ndarray::ArrayView1<'_, f64>| Ok(x.dot(&x)),
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(17),
        &options,
        None,
    )
    .unwrap();
    let mut records = Vec::new();
    let mut seen = [false; 4];
    for record in &run.history {
        let Some(PopulationDetails::DifferentialEvolution {
            starting_population,
            donor_indices,
            donors,
            trials,
            accepted,
            strategy_indices: Some(strategies),
            starting_best_index,
            donor_coordinates,
            forced_coordinates,
            adaptation: Some(a),
            ..
        }) = &record.details
        else {
            panic!("missing SaDE record")
        };
        let t = accepted.iter().position(|&flag| flag).unwrap_or(0);
        let strategy = strategies[t];
        if seen[strategy] {
            continue;
        }
        seen[strategy] = true;
        records.push(PopulationStageRecord::DifferentialEvolution {
            iteration: record.iteration,
            starting_population: starting_population.view(),
            donor_indices: donor_indices.view(),
            donor_vectors: donors.view(),
            trial_vectors: trials.view(),
            accepted,
            strategy_indices: Some(strategies),
            starting_best_index: *starting_best_index,
            donor_coordinates: Some(donor_coordinates.view()),
            forced_coordinates: Some(forced_coordinates),
            adaptation: Some(DifferentialStageAdaptation {
                mutation_factors: &a.mutation_factors,
                crossover_probabilities: &a.crossover_probabilities,
                member_mutation_factors: None,
                member_crossover_probabilities: None,
                strategy_probabilities: a.strategy_probabilities.as_ref(),
                attraction_factors: a.attraction_factors.as_deref(),
            }),
        });
    }
    assert!(seen.into_iter().all(|included| included));
    let history = history_of(&lower, &upper, records);
    let style = PopulationStageOptions::default();
    for (i, record) in history.records.iter().enumerate() {
        let PopulationStageRecord::DifferentialEvolution {
            starting_population: start,
            donor_indices: ids,
            strategy_indices: Some(strategies),
            starting_best_index: Some(best),
            accepted,
            donor_vectors: donors,
            ..
        } = record
        else {
            unreachable!()
        };
        let t = accepted.iter().position(|&flag| flag).unwrap_or(0);
        let k = strategies[t];
        let data = population_stage_data(&history, Some(i), None, &style).unwrap();
        let title = data.title.join(" ");
        assert!(title.contains(
            [
                "DE/rand/1/bin",
                "DE/rand-to-best/2/bin",
                "DE/rand/2/bin",
                "DE/current-to-rand/1"
            ][k]
        ));
        assert!(title.contains("Strategy probability"));
        assert_eq!(title.contains("no crossover"), k == 3);
        assert_eq!(title.contains("CR ="), k != 3);
        let point = |i| [start[(i, 0)], start[(i, 1)]];
        let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|j| point(ids[(t, j)]));
        let base = if k == 1 || k == 3 { point(t) } else { a };
        let differences = match k {
            0 => vec![vec![c, b]],
            1 => vec![vec![point(t), point(*best)], vec![b, a], vec![d, c]],
            2 => vec![vec![c, b], vec![e, d]],
            _ => vec![vec![point(t), a], vec![c, b]],
        };
        let selection = &data.panels[0].highlight;
        assert_eq!(selection.rings.len(), [4, 6, 6, 4][k]);
        let donor = &data.panels[1].highlight;
        assert_eq!(donor.links, differences);
        assert_eq!(donor.step, Some([base, [donors[(t, 0)], donors[(t, 1)]]]));
        let trial = &data.panels[2].highlight;
        assert_eq!(trial.links.is_empty(), k == 3);
        assert_eq!(trial.rings[1].point, donor.step.unwrap()[1]);
        // Even when two marks overlap, callers can identify both recorded roles.
        assert_eq!(trial.rings[1].name.as_deref(), Some("donor"));
        assert_eq!(trial.rings[2].name.as_deref(), Some("trial"));
    }
    for figure in [
        FigureOptions::default(),
        FigureOptions::with_shape(FigureShape::Square, FigureColumn::Single),
    ] {
        let mut size = None;
        for i in 0..history.records.len() {
            let frame = population_stage_svg(&history, Some(i), None, &style, &figure).unwrap();
            let current = svg_size(&frame.svg);
            assert_eq!(size.get_or_insert(current.clone()), &current);
        }
        population_stage_svg(&history, None, None, &style, &figure).unwrap();
    }
}

/// Invalid histories, options, and frame indices are input errors before any drawing.
#[test]
fn invalid_stage_inputs_are_rejected_before_drawing() {
    let (lower, upper, mut records) = six_member_history(PopulationStage::DifferentialEvolution, 3);
    let (_, _, genetic) = six_member_history(PopulationStage::GeneticAlgorithm, 3);
    let (_, _, swarm) = six_member_history(PopulationStage::ParticleSwarm, 3);
    let plot = FigureOptions::default();
    let options = PopulationStageOptions::default();
    let invalid = |history: &PopulationStageHistory<'_>,
                   frame: Option<usize>,
                   options: &PopulationStageOptions,
                   plot: &FigureOptions| {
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
    let budget = FigureOptions {
        max_points: 20,
        ..FigureOptions::default()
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

/// Stage legend keys are 1.6 legend sizes long and copy the radius of their plotted circles.
#[test]
fn stage_keys_follow_the_legend_size_and_the_plotted_radius() {
    let (lower, upper, swarm) = six_member_history(PopulationStage::ParticleSwarm, 2);
    let history = history_of(&lower, &upper, vec![swarm[0].view()]);
    let plot = FigureOptions {
        legend_font_size: 20.0,
        ..FigureOptions::default()
    };
    let svg = population_stage_svg(&history, Some(0), None, &named(2), &plot)
        .unwrap()
        .svg;
    let elements = svg_elements::elements(&svg);
    // The links key is the path just before its entry text: 1.6 times 20 pixels long.
    let text = elements
        .iter()
        .position(|e| e.name == "text" && e.markup.starts_with("links to its"))
        .unwrap();
    let key = &elements[text - 1];
    assert_eq!(key.name, "path");
    let length = horizontal_extent(&key.attributes["d"]);
    assert!((length - 32.0).abs() < 0.01, "{length}");
    // Each circle style (fill, outline, and dashes) has one radius, in the panel and in its key.
    let mut radii: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
    for circle in elements.iter().filter(|e| e.name == "circle") {
        let mut style = circle.attributes.clone();
        for place in ["cx", "cy", "r"] {
            style.remove(place);
        }
        let radius = circle.number("r");
        let entry = radii.entry(format!("{style:?}")).or_default();
        if !entry.iter().any(|&r| (r - radius).abs() < 0.01) {
            entry.push(radius);
        }
    }
    assert!(radii.values().all(|r| r.len() == 1), "{radii:?}");
}

/// Return the horizontal extent of an SVG path of straight segments (`M`, `L`, `H`, `V`, and
/// their relative forms).
fn horizontal_extent(d: &str) -> f64 {
    let mut commands: Vec<(char, Vec<f64>)> = Vec::new();
    let mut number = String::new();
    let flush = |number: &mut String, commands: &mut Vec<(char, Vec<f64>)>| {
        if !number.is_empty() {
            let value = number.parse().expect("path number");
            commands.last_mut().expect("path command").1.push(value);
            number.clear();
        }
    };
    for c in d.chars() {
        if c.is_ascii_alphabetic() && c != 'e' && c != 'E' {
            flush(&mut number, &mut commands);
            commands.push((c, Vec::new()));
        } else if c == ',' || c.is_whitespace() {
            flush(&mut number, &mut commands);
        } else if c == '-' && !number.is_empty() && !number.ends_with(['e', 'E']) {
            flush(&mut number, &mut commands);
            number.push(c);
        } else {
            number.push(c);
        }
    }
    flush(&mut number, &mut commands);
    let mut x = 0.0;
    let mut xs = Vec::new();
    for (command, values) in commands {
        match command {
            'M' | 'L' => values.chunks(2).for_each(|p| {
                x = p[0];
                xs.push(x);
            }),
            'm' | 'l' => values.chunks(2).for_each(|p| {
                x += p[0];
                xs.push(x);
            }),
            'H' => values.iter().for_each(|&v| {
                x = v;
                xs.push(x);
            }),
            'h' => values.iter().for_each(|&v| {
                x += v;
                xs.push(x);
            }),
            'V' | 'v' => {}
            other => panic!("unsupported path command {other}"),
        }
    }
    let low = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let high = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    high - low
}
