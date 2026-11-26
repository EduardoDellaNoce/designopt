//! Protect the saved figure data of the UAV product-family study: the JSON form shared with DesignOptPy, the figures
//! that it draws, and the checks that reject a malformed file before a redraw creates its run folder. Also protect the
//! settings record of the study files.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::DesignOptError;
use designopt_examples::uav_figures::{
    FigureCount, FigureSelection, UavFigureOptions, write_family_figures,
};
use designopt_examples::uav_product_family::UavStudyOptions;
use designopt_examples::uav_results::{UavFigureData, settings_value};
use serde_json::Value;

/// Read one reference vector of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return the figure data value of the G345 reference vector.
fn vector_figure_data() -> Value {
    reference_vector("G345-uav-figure-data.json")["figure_data"].clone()
}

/// Draw `data` with `selection` and the default display settings and return the count.
fn count_figures(data: &UavFigureData, selection: FigureSelection) -> FigureCount {
    write_family_figures(
        data,
        &selection,
        &UavFigureOptions::default(),
        &mut |_| Ok(()),
        &mut |_| {},
    )
    .unwrap()
}

/// The figure data of DesignOptPy decode, encode to the same JSON value, and draw every figure of the contract.
///
/// Fixture: `G345-uav-figure-data.json`, the `figure_data` value that the DesignOptPy encoder writes for synthetic data:
/// five products, unit squares (one face) and unit cubes (six faces), per component a box family with one searched and
/// one unsearched assignment and a component family with one searched assignment, one nonfinite cost, and no
/// compensation, metaheuristic, or run histories. Tolerance: exact `serde_json::Value` equality (the parser has
/// `float_roundtrip`). Expected figures: `FigureCount { summary: 10, case: 0 }` (two summary figures per component), and
/// with assignment figures ten case figures, one per searched assignment.
///
/// Regression: a key, a kind, or a tag that differs from DesignOptPy, or a figure that the figure data cannot reach.
#[test]
fn figure_data_matches_the_designoptpy_reference_vector() {
    let value = vector_figure_data();
    let data = UavFigureData::from_json(&value).unwrap();
    assert_eq!(data.to_json(), value);
    assert_eq!(UavFigureData::from_json(&data.to_json()).unwrap(), data);
    assert_eq!(
        count_figures(&data, FigureSelection::default()),
        FigureCount {
            summary: 10,
            case: 0
        }
    );
    let searched = count_figures(
        &data,
        FigureSelection {
            assignment_figures: true,
            search_metric_figures: true,
        },
    );
    assert_eq!(searched.case, 10);
}

/// Return the vector figure data with one change applied by `change`.
fn changed(change: impl FnOnce(&mut Value)) -> Value {
    let mut value = vector_figure_data();
    change(&mut value);
    value
}

/// Malformed figure data fail at the key path of the first malformed value, and more products than product colors
/// fail at `products`.
///
/// Fixture: the G345 vector with one change each: no product spaces of the frame component; a box bound with one
/// coordinate; a component-family assignment without its second group bounds; a 2D catalogue hull without a face; and
/// six products (a sixth name, a copy of the last product space in every component, and the last group label repeated
/// in every assignment). Expected: `InvalidInput("the figure data of the results file is malformed at <path>")` with the
/// paths `figure_data.components[1].spaces`, `figure_data.components[1].spaces[0].box.lower`,
/// `figure_data.components[1].families[1].assignments[0].group_bounds`, `figure_data.components[1].catalogue_hull.faces`,
/// and `figure_data.products`.
///
/// Regression: such a file decodes and fails later in the drawing, after a redraw created its run folder.
#[test]
fn malformed_figure_data_fail_at_their_key_path() {
    let cases = [
        (
            changed(|value| value["components"][1]["spaces"] = Value::Array(Vec::new())),
            "figure_data.components[1].spaces",
        ),
        (
            changed(|value| {
                value["components"][1]["spaces"][0]["box"]["lower"] = serde_json::json!([0.0]);
            }),
            "figure_data.components[1].spaces[0].box.lower",
        ),
        (
            changed(|value| {
                value["components"][1]["families"][1]["assignments"][0]["group_bounds"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }),
            "figure_data.components[1].families[1].assignments[0].group_bounds",
        ),
        (
            changed(|value| {
                value["components"][1]["catalogue_hull"]["faces"] = Value::Array(Vec::new());
            }),
            "figure_data.components[1].catalogue_hull.faces",
        ),
        (
            changed(|value| {
                value["products"]
                    .as_array_mut()
                    .unwrap()
                    .push(Value::from("sixth"));
                for component in value["components"].as_array_mut().unwrap() {
                    let spaces = component["spaces"].as_array_mut().unwrap();
                    let last = spaces.last().unwrap().clone();
                    spaces.push(last);
                    for family in component["families"].as_array_mut().unwrap() {
                        for assignment in family["assignments"].as_array_mut().unwrap() {
                            let groups = assignment["groups"].as_array_mut().unwrap();
                            let last = groups.last().unwrap().clone();
                            groups.push(last);
                        }
                    }
                }
            }),
            "figure_data.products",
        ),
    ];
    for (value, path) in cases {
        match UavFigureData::from_json(&value) {
            Err(DesignOptError::InvalidInput(message)) => assert_eq!(
                message,
                format!("the figure data of the results file is malformed at {path}")
            ),
            other => panic!("{path}: expected an input error, got {other:?}"),
        }
    }
}

/// The cost figures read the finite costs alone, not the saved design coordinates.
///
/// Fixture: the G345 vector, and a copy in which the `design` of every assignment is the unavailable tag. Each
/// component has two assignments with a finite cost and one with an infinite cost. Expected: both records draw the five
/// `cost-vs-number-of-designs` figures with the same SVG text.
///
/// Regression: an assignment with a finite cost but no saved design (a file of DesignOptPy can hold one) leaves the
/// cost figure, so a redraw loses saved costs.
#[test]
fn cost_figures_do_not_need_the_saved_designs() {
    let cost_figures = |value: &Value| -> Vec<String> {
        let data = UavFigureData::from_json(value).unwrap();
        let mut figures = Vec::new();
        write_family_figures(
            &data,
            &FigureSelection::default(),
            &UavFigureOptions::default(),
            &mut |figure| {
                if figure.name.ends_with("/cost-vs-number-of-designs") {
                    figures.push(figure.plot.svg);
                }
                Ok(())
            },
            &mut |_| {},
        )
        .unwrap();
        figures
    };
    let without_designs = changed(|value| {
        for component in value["components"].as_array_mut().unwrap() {
            for family in component["families"].as_array_mut().unwrap() {
                for assignment in family["assignments"].as_array_mut().unwrap() {
                    assignment["design"] = serde_json::json!({"state": "unavailable"});
                }
            }
        }
    });
    let saved = cost_figures(&vector_figure_data());
    assert_eq!(saved.len(), 5);
    assert_eq!(cost_figures(&without_designs), saved);
}

/// The settings record keeps the effective seed-repair controls, with the nested solver and line-search records.
///
/// Fixture: `UavStudyOptions::default()`, and a copy with `seed_repair.solver.use_bfgs = false` and
/// `seed_repair.line_search.sufficient_decrease_fraction = 0.25`. Expected: the default settings hold
/// `seed_repair.solver.use_bfgs = true`, `seed_repair.solver.common.max_iterations = 60` (the study default), and
/// `seed_repair.line_search.sufficient_decrease_fraction = 1e-4`; the changed settings hold `false` and `0.25`.
///
/// Regression: a settings record that keeps only the repair controls of the binary options, so two runs with other
/// repair solver controls save the same settings.
#[test]
fn settings_record_the_nested_seed_repair_controls() {
    let defaults = UavStudyOptions::default();
    let mut changed = defaults.clone();
    changed.seed_repair.solver.use_bfgs = false;
    changed.seed_repair.line_search.sufficient_decrease_fraction = 0.25;
    let saved = settings_value(&defaults, false)["seed_repair"].clone();
    assert_eq!(saved["solver"]["use_bfgs"], true);
    assert_eq!(saved["solver"]["common"]["max_iterations"], 60);
    assert_eq!(saved["line_search"]["sufficient_decrease_fraction"], 1e-4);
    let saved = settings_value(&changed, false)["seed_repair"].clone();
    assert_eq!(saved["solver"]["use_bfgs"], false);
    assert_eq!(saved["line_search"]["sufficient_decrease_fraction"], 0.25);
}
