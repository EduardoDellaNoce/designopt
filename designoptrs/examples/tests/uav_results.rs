//! Protect the saved figure data of the UAV (unmanned aerial vehicle) product-family study: the JSON
//! form shared with DesignOptPy, its figures, the malformed-file checks, and the settings record.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::DesignOptError;
use designopt_examples::uav_figures::{
    FigureCount, FigureSelection, UavFigureOptions, write_family_figures,
};
use designopt_examples::uav_product_family::UavStudyOptions;
use designopt_examples::uav_results::{UavFigureData, settings_value};
use designopt_point::constrained::SqpHessian;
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
#[test]
fn figure_data_matches_the_designoptpy_reference_vector() {
    let value = vector_figure_data();
    let data = UavFigureData::from_json(&value).unwrap();
    // Exact `serde_json::Value` equality holds, because the parser has `float_roundtrip`.
    assert_eq!(data.to_json(), value);
    assert_eq!(UavFigureData::from_json(&data.to_json()).unwrap(), data);
    // Seven summary figures for each of the five components: the solution spaces of all products and of each of
    // the five products, and the cost.
    assert_eq!(
        count_figures(&data, FigureSelection::default()),
        FigureCount {
            summary: 35,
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
    // One case figure per searched assignment: two per component.
    assert_eq!(searched.case, 10);
}

/// Return the vector figure data with one change applied by `change`.
fn changed(change: impl FnOnce(&mut Value)) -> Value {
    let mut value = vector_figure_data();
    change(&mut value);
    value
}

/// Malformed figure data fail at decoding with the key path of the first malformed value.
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
    // A DesignOptPy file can hold an assignment with a finite cost but no saved design.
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
#[test]
fn settings_record_the_nested_seed_repair_controls() {
    let defaults = UavStudyOptions::default();
    let mut changed = defaults.clone();
    changed.seed_repair.solver.hessian = SqpHessian::default();
    changed.seed_repair.line_search.sufficient_decrease_fraction = 0.25;
    let saved = settings_value(&defaults, false)["seed_repair"].clone();
    assert_eq!(saved["solver"]["hessian"], "DampedBfgs");
    assert_eq!(saved["solver"]["common"]["max_iterations"], 60);
    assert_eq!(saved["line_search"]["sufficient_decrease_fraction"], 1e-4);
    let saved = settings_value(&changed, false)["seed_repair"].clone();
    assert!(saved["solver"]["hessian"]["FiniteDifferences"].is_object());
    assert_eq!(saved["line_search"]["sufficient_decrease_fraction"], 0.25);
}
