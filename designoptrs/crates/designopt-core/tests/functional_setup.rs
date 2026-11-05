//! Functional setup follows node placement, fixed-node replacement, and component-data expansion contracts.

use designopt_core::{ContinuousMappingOptions, ContinuousVariableMapping};
use ndarray::{Array1, Array2, array};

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
    assert_eq!(setup.functional_bounds, Array2::zeros((2, 0)));
    assert_eq!(setup.initial_design, Array1::zeros(0));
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
