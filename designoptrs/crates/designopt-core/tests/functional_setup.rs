//! Functional setup follows node placement, fixed-node replacement, and component-data expansion contracts.

use designopt_core::{ContinuousMappingOptions, ContinuousVariableMapping, DesignOptError};
use ndarray::{Array1, Array2, array};
use serde_json::Value;

/// Each variable expands its independent values and component membership over its surviving free nodes.
#[test]
fn design_space_setup_expands_bounds_initial_values_and_component_groups() {
    let settings = ContinuousMappingOptions {
        number_of_free_interpolation_nodes: vec![2, 1],
        component_indices: vec![vec![0], vec![1], vec![1, 0, 1], vec![]],
        ..Default::default()
    };
    let setup = ContinuousVariableMapping::from_design_spaces(
        (),
        array![[0.0, 2.0], [1.0, 4.0]].view(),
        array![[-1.0, 10.0], [1.0, 20.0]].view(),
        array![0.0, 15.0].view(),
        &settings,
    )
    .unwrap();
    assert_eq!(
        setup.functional_bounds,
        array![[-1.0, -1.0, 10.0], [1.0, 1.0, 20.0]]
    );
    assert_eq!(setup.initial_design, array![0.0, 0.0, 15.0]);
    assert_eq!(
        setup.component_indices,
        vec![vec![0, 1], vec![2], vec![2, 0, 1, 2], vec![]]
    );
    let functions = setup
        .mapping
        .build_functions(setup.initial_design.view().insert_axis(ndarray::Axis(0)))
        .unwrap();
    assert_eq!(functions[0][0].locations(), &array![0.0, 1.0]);
    assert_eq!(functions[0][1].locations(), &array![3.0]);
}

/// Fixed constraints replace coincident free nodes, preserve unavailable markers, and permit all-fixed setup data.
#[test]
fn fixed_supports_replace_free_nodes_before_setup_data_expansion() {
    let settings = ContinuousMappingOptions {
        number_of_free_interpolation_nodes: vec![3],
        fixed_point_locations: Some(array![[0.5], [0.5], [f64::NAN]]),
        fixed_point_values: Some(array![[2.0], [2.0], [f64::INFINITY]]),
        component_indices: vec![vec![0]],
        ..Default::default()
    };
    let setup = ContinuousVariableMapping::from_design_spaces(
        (),
        array![[0.0], [1.0]].view(),
        array![[-f64::INFINITY], [f64::INFINITY]].view(),
        array![0.0].view(),
        &settings,
    )
    .unwrap();
    assert_eq!(setup.mapping.n_discrete_values(), 2);
    assert_eq!(setup.initial_design, array![0.0, 0.0]);
    let functions = setup
        .mapping
        .build_functions(array![[0.0, 1.0]].view())
        .unwrap();
    assert_eq!(functions[0][0].evaluate_at(0.5).unwrap(), 2.0);
    let fixed = ContinuousMappingOptions {
        fixed_point_locations: Some(array![[0.5]]),
        fixed_point_values: Some(array![[2.0]]),
        component_indices: vec![vec![0]],
        ..Default::default()
    };
    let setup = ContinuousVariableMapping::from_design_spaces(
        (),
        array![[0.0], [1.0]].view(),
        array![[0.0], [1.0]].view(),
        array![0.0].view(),
        &fixed,
    )
    .unwrap();
    assert_eq!(setup.functional_bounds, Array2::<f64>::zeros((2, 0)));
    assert_eq!(setup.initial_design, Array1::<f64>::zeros(0));
    assert_eq!(setup.component_indices, vec![Vec::<usize>::new()]);
    let mut contradictory = fixed;
    contradictory.fixed_point_locations = Some(array![[0.5], [0.5]]);
    contradictory.fixed_point_values = Some(array![[1.0], [2.0]]);
    assert!(
        ContinuousVariableMapping::from_design_spaces(
            (),
            array![[0.0], [1.0]].view(),
            array![[0.0], [1.0]].view(),
            array![0.0].view(),
            &contradictory
        )
        .is_err()
    );
}

/// An equal-endpoint location interval has one distinct midpoint and accepts only one requested free node.
#[test]
fn equal_endpoint_domains_accept_one_node_and_reject_coincident_node_grids() {
    let setup = ContinuousVariableMapping::from_design_spaces(
        (),
        array![[2.0], [2.0]].view(),
        array![[0.0], [1.0]].view(),
        array![0.4].view(),
        &Default::default(),
    )
    .unwrap();
    let curves = setup.mapping.build_functions(array![[0.6]].view()).unwrap();
    assert_eq!(curves[0][0].locations(), &array![2.0]);
    assert_eq!(curves[0][0].evaluate_at(2.0).unwrap(), 0.6);
    assert!(
        ContinuousVariableMapping::from_design_spaces(
            (),
            array![[2.0], [2.0]].view(),
            array![[0.0], [1.0]].view(),
            array![0.4].view(),
            &ContinuousMappingOptions {
                number_of_free_interpolation_nodes: vec![2],
                ..Default::default()
            },
        )
        .is_err()
    );
}

/// Decode a number, or the tag `{state: nonfinite, value: NAME}`, as in `general_number_format.rs`.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// Decode a vector of numbers.
fn vector(value: &Value) -> Array1<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Decode a matrix `{shape, data}`, or `None` for the tag `{state: unavailable}`.
fn optional_matrix(value: &Value) -> Option<Array2<f64>> {
    if value
        .get("state")
        .is_some_and(|state| state == "unavailable")
    {
        return None;
    }
    let shape: Vec<usize> = serde_json::from_value(value["shape"].clone()).unwrap();
    Some(Array2::from_shape_vec((shape[0], shape[1]), vector(&value["data"]).to_vec()).unwrap())
}

/// Explicit free nodes give the DesignOptPy parameter points and the expanded setup data.
///
/// Each case of `G065-explicit-free-nodes.json` sets `free_interpolation_nodes`. The expanded bounds, the
/// initial design, and the component indices compare exactly. The mapping keeps its free nodes private,
/// so the test reads the parameter points through the curves: the design row `[10, 11, ...]` gives free
/// node `k` (in variable order) the value `10 + k`, each curve must take that value at its free node, and
/// its support locations must be the free nodes together with the fixed points of the case. The error
/// cases compare the input error message exactly.
/// Regression: explicit nodes that need manual expansion, fixed points that do not replace coincident
/// nodes, or invalid or conflicting nodes that pass.
#[test]
fn explicit_free_nodes_match_reference_vectors() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G065-explicit-free-nodes.json");
    let file: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in file["cases"].as_array().unwrap() {
        let label = case["name"].as_str().unwrap();
        let settings = ContinuousMappingOptions {
            number_of_free_interpolation_nodes: vec![
                case["number_of_free_interpolation_nodes"].as_u64().unwrap() as usize,
            ],
            free_interpolation_nodes: Some(
                case["free_interpolation_nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(vector)
                    .collect(),
            ),
            fixed_point_locations: optional_matrix(&case["fixed_point_locations"]),
            fixed_point_values: optional_matrix(&case["fixed_point_values"]),
            component_indices: serde_json::from_value(case["component_indices"].clone()).unwrap(),
            ..Default::default()
        };
        let setup = ContinuousVariableMapping::from_design_spaces(
            (),
            optional_matrix(&case["base_variable_bounds"])
                .unwrap()
                .view(),
            optional_matrix(&case["functional_bounds"]).unwrap().view(),
            vector(&case["initial_design"]).view(),
            &settings,
        );
        let expected = &case["expected"];
        if let Some(message) = expected.get("message") {
            match setup {
                Err(DesignOptError::InvalidInput(actual)) => {
                    assert_eq!(actual, *message, "{label}")
                }
                Err(other) => panic!("{label}: expected an input error, got {other}"),
                Ok(_) => panic!("{label}: expected an input error"),
            }
            continue;
        }
        let setup = setup.unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(
            setup.functional_bounds,
            optional_matrix(&expected["functional_bounds"]).unwrap(),
            "{label}"
        );
        assert_eq!(
            setup.initial_design,
            vector(&expected["initial_design"]),
            "{label}"
        );
        let components: Vec<Vec<usize>> =
            serde_json::from_value(expected["component_indices"].clone()).unwrap();
        assert_eq!(setup.component_indices, components, "{label}");
        let points: Vec<Array1<f64>> = expected["parameter_points"]
            .as_array()
            .unwrap()
            .iter()
            .map(vector)
            .collect();
        let width: usize = points.iter().map(Array1::len).sum();
        assert_eq!(setup.mapping.n_discrete_values(), width, "{label}");
        let row = Array1::from_iter((0..width).map(|k| 10.0 + k as f64));
        let curves = setup
            .mapping
            .build_functions(row.view().insert_axis(ndarray::Axis(0)))
            .unwrap();
        let fixed = settings.fixed_point_locations.as_ref();
        let mut column = 0;
        for (variable, nodes) in points.iter().enumerate() {
            let curve = &curves[0][variable];
            let mut support: Vec<f64> = nodes.to_vec();
            support.extend(
                fixed
                    .map(|locations| locations.column(variable).to_vec())
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|location| !location.is_nan()),
            );
            support.sort_by(f64::total_cmp);
            assert_eq!(curve.locations().to_vec(), support, "{label}");
            for &node in nodes {
                assert_eq!(
                    curve.evaluate_at(node).unwrap(),
                    row[column],
                    "{label}: free node {node}"
                );
                column += 1;
            }
        }
    }
}
