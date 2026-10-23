//! Protect analytic mechanics, rejected structures, geometry reuse, and sparse scale behavior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{
    ConditionEstimateKind, TrussAnalysisOptions, TrussError, TrussGeometry, TrussModel,
    analyze_truss, analyze_truss_with_options, prepare_truss_geometry,
    prescribed_displacements_from_mask, truss_strain, truss_stress,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, array};

/// Require two finite values to agree within the supplied absolute tolerance.
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tolerance,
        "actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

/// Return a two-unit bar with area two, modulus 100, one prescribed endpoint, and one axial load.
fn supported_bar(load: f64, support: f64) -> TrussModel {
    TrussModel::new(
        array![[0.0], [2.0]],
        array![[0, 1]],
        2.0,
        100.0,
        array![[0.0], [load]],
        array![[support], [f64::NAN]],
    )
    .unwrap()
}

/// Verify tensile and compressive force signs, support settlement, reactions, strain, and stress analytically.
#[test]
fn axial_loads_and_support_settlement_give_analytic_responses() {
    for load in [10.0, -10.0] {
        let model = supported_bar(load, 0.2);
        let result = analyze_truss_with_options(
            &model,
            None,
            &TrussAnalysisOptions {
                keep_diagnostics: true,
            },
        )
        .unwrap();
        close(result.displacements[[1, 0]], 0.2 + load / 100.0, 1e-14);
        close(result.reactions[[0, 0]], -load, 1e-12);
        close(result.reactions[[1, 0]], 0.0, 0.0);
        close(result.axial_force[0], load, 1e-12);
        close(result.stress[0], load / 2.0, 1e-12);
        close(result.strain[0], load / 200.0, 1e-12);
        close(result.conditioning_estimate, 1.0, 1e-14);
        assert!(result.equilibrium_backward_error <= 1e-8);
        assert!(!result.conditioning_warning);
        assert_eq!(
            result.condition_estimate_kind,
            ConditionEstimateKind::ExactOneNorm
        );
        let diagnostic = result.diagnostics.unwrap();
        assert_eq!(diagnostic.refinement_steps, 1);
        assert_eq!(diagnostic.rigidity.free_coordinates, 1);
        assert!(!diagnostic.rigidity_reused);
    }
}

/// Verify fully prescribed motion produces reaction forces even without a free-coordinate solve.
#[test]
fn prescribed_extension_and_applied_support_loads_give_reactions() {
    let model = TrussModel::new(
        array![[0.0], [1.0]],
        array![[0, 1]],
        2.0,
        10.0,
        array![[3.0], [4.0]],
        array![[0.0], [0.1]],
    )
    .unwrap();
    let result = analyze_truss(&model, None).unwrap();
    close(result.axial_force[0], 2.0, 1e-14);
    close(result.reactions[[0, 0]], -5.0, 1e-14);
    close(result.reactions[[1, 0]], -2.0, 1e-14);
    close(
        truss_strain(
            model.node_positions().view(),
            result.displacements.view(),
            model.connectivity().view(),
        )
        .unwrap()[0],
        0.1,
        1e-14,
    );
    close(
        truss_stress(result.axial_force.view(), 2.0).unwrap()[0],
        1.0,
        1e-14,
    );
    assert!(result.diagnostics.is_none());
}

/// Verify projections in three dimensions against a bar aligned with the `(1,2,2)` direction.
#[test]
fn inclined_three_dimensional_bar_has_correct_directional_response() {
    let model = TrussModel::new(
        array![[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]],
        array![[0, 1]],
        2.0,
        30.0,
        array![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        prescribed_displacements_from_mask(array![[true, true, true], [false, true, true]].view()),
    )
    .unwrap();
    let response = analyze_truss(&model, None).unwrap();
    close(response.displacements[[1, 0]], 4.5, 1e-12);
    close(response.axial_force[0], 30.0, 1e-12);
    close(response.reactions[[0, 0]], -10.0, 1e-12);
    close(response.reactions[[1, 1]], 20.0, 1e-12);
    close(response.reactions[[1, 2]], 20.0, 1e-12);
}

/// Verify reused geometry uses current material stiffness and current applied loads.
#[test]
fn prepared_geometry_reuses_geometry_and_refreshes_properties_and_loads() {
    let original = supported_bar(10.0, 0.0);
    let geometry = prepare_truss_geometry(&original).unwrap();
    let changed = original
        .with_properties_and_loads(4.0, 50.0, array![[0.0], [20.0]])
        .unwrap();
    let response = analyze_truss_with_options(
        &changed,
        Some(&geometry),
        &TrussAnalysisOptions {
            keep_diagnostics: true,
        },
    )
    .unwrap();
    close(response.displacements[[1, 0]], 0.2, 1e-14);
    close(response.axial_force[0], 20.0, 1e-12);
    close(response.stress[0], 5.0, 1e-12);
    assert!(response.diagnostics.unwrap().rigidity_reused);
    let wrong = TrussGeometry::new(array![[0.0], [3.0]], array![[0, 1]], None).unwrap();
    assert!(matches!(
        analyze_truss(&changed, Some(&wrong)),
        Err(TrussError::InvalidInput(_))
    ));
    let unsupported = TrussModel::new(
        original.node_positions().clone(),
        original.connectivity().clone(),
        2.0,
        100.0,
        Array2::zeros((2, 1)),
        Array2::from_elem((2, 1), f64::NAN),
    )
    .unwrap();
    assert!(matches!(
        analyze_truss(&unsupported, Some(&geometry)),
        Err(TrussError::DesignRejected(_))
    ));
}

/// Reject unloaded mechanisms, dependent directions, zero lengths, and unresolved endpoint separations.
#[test]
fn geometry_and_rigidity_failures_reject_structures_without_load_dependence() {
    let unsupported = TrussModel::new(
        array![[0.0], [1.0]],
        array![[0, 1]],
        1.0,
        1.0,
        Array2::zeros((2, 1)),
        Array2::from_elem((2, 1), f64::NAN),
    )
    .unwrap();
    assert!(matches!(
        analyze_truss(&unsupported, None),
        Err(TrussError::DesignRejected(_))
    ));
    let collinear = TrussModel::new(
        array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
        array![[0, 1], [2, 1]],
        1.0,
        1.0,
        Array2::zeros((3, 2)),
        array![[0.0, 0.0], [f64::NAN, f64::NAN], [0.0, 0.0]],
    )
    .unwrap();
    assert!(matches!(
        analyze_truss(&collinear, None),
        Err(TrussError::DesignRejected(_))
    ));
    for end in [0.0, 1.0_f64.next_up() - 1.0] {
        let start = if end == 0.0 { 0.0 } else { 1.0 };
        let positions = array![[start], [start + end]];
        assert!(matches!(
            TrussGeometry::new(positions, array![[0, 1]], None),
            Err(TrussError::DesignRejected(_))
        ));
    }
}

/// Preserve representable sensitive structures and signal sensitivity separately from verified equilibrium.
#[test]
fn ill_conditioned_rigid_geometry_reports_sensitivity_without_false_singularity() {
    let model = TrussModel::new(
        array![[-1.0, 0.0], [1.0, 0.0], [0.0, 1e-7]],
        array![[0, 2], [1, 2]],
        1.0,
        1.0,
        array![[0.0, 0.0], [0.0, 0.0], [0.0, -1.0]],
        array![[0.0, 0.0], [0.0, 0.0], [f64::NAN, f64::NAN]],
    )
    .unwrap();
    let response = analyze_truss(&model, None).unwrap();
    assert!(response.conditioning_estimate > 1e12);
    assert!(response.conditioning_warning);
    assert!(response.equilibrium_backward_error <= 1e-8);
    close(
        response.reactions[[0, 1]] + response.reactions[[1, 1]],
        1.0,
        1e-10,
    );
}

/// Keep a tiny supported component's rigidity decision unchanged when independent supported bars are added.
#[test]
fn independent_components_keep_local_rigidity_thresholds() {
    for independent_bars in [0, 511] {
        let nodes = 3 + 2 * independent_bars;
        let mut positions = Array2::zeros((nodes, 2));
        positions[[0, 0]] = -1.0;
        positions[[1, 0]] = 1.0;
        positions[[2, 1]] = 1e-14;
        let mut supports = Array2::zeros((nodes, 2));
        supports[[2, 0]] = f64::NAN;
        supports[[2, 1]] = f64::NAN;
        let mut connectivity = Array2::zeros((2 + independent_bars, 2));
        connectivity.row_mut(0).assign(&array![0, 2]);
        connectivity.row_mut(1).assign(&array![1, 2]);
        for bar in 0..independent_bars {
            let first = 3 + 2 * bar;
            positions[[first, 0]] = (3 + 2 * bar) as f64;
            positions[[first + 1, 0]] = (4 + 2 * bar) as f64;
            connectivity[[bar + 2, 0]] = first;
            connectivity[[bar + 2, 1]] = first + 1;
            supports[[first + 1, 0]] = f64::NAN;
        }
        let model = TrussModel::new(
            positions,
            connectivity,
            1.0,
            1.0,
            Array2::zeros((nodes, 2)),
            supports,
        )
        .unwrap();
        let response = analyze_truss(&model, None).unwrap();
        assert!(response.conditioning_warning);
        assert!(response.displacements.iter().all(|value| *value == 0.0));
        assert_eq!(response.equilibrium_backward_error, 0.0);
    }
}

/// Verify a 500-node heterogeneous chain against serial spring compliance with linear sparse storage.
#[test]
fn long_chain_uses_updated_element_properties_and_sparse_storage() {
    let nodes = 500;
    let positions = Array2::from_shape_fn((nodes, 1), |(node, _)| node as f64);
    let connectivity = Array2::from_shape_fn((nodes - 1, 2), |(element, end)| element + end);
    let areas = Array1::from_shape_fn(nodes - 1, |element| {
        1.0 + element as f64 / (nodes - 2) as f64
    });
    let mut supports = Array2::from_elem((nodes, 1), f64::NAN);
    supports[[0, 0]] = 0.0;
    let mut loads = Array2::zeros((nodes, 1));
    loads[[nodes - 1, 0]] = 1.0;
    let model =
        TrussModel::new(positions, connectivity, areas.clone(), 2.0, loads, supports).unwrap();
    let response = analyze_truss_with_options(
        &model,
        None,
        &TrussAnalysisOptions {
            keep_diagnostics: true,
        },
    )
    .unwrap();
    let mut expected = 0.0;
    for node in 1..nodes {
        expected += 1.0 / (2.0 * areas[node - 1]);
        close(response.displacements[[node, 0]], expected, 2e-8);
    }
    for force in &response.axial_force {
        close(*force, 1.0, 2e-10);
    }
    close(response.reactions[[0, 0]], -1.0, 2e-10);
    assert_eq!(
        response.condition_estimate_kind,
        ConditionEstimateKind::DeterministicLowerBound
    );
    let diagnostics = response.diagnostics.unwrap();
    assert!(diagnostics.stiffness_nonzeros <= 3 * nodes);
    assert!(diagnostics.rigidity.compatibility_nonzeros <= 2 * nodes);
}

/// Keep malformed finite-domain inputs and arithmetic overflow separate from physical structural rejection.
#[test]
fn invalid_mechanical_inputs_and_range_failures_are_distinct() {
    assert!(matches!(
        TrussModel::new(
            array![[0.0], [1.0]],
            array![[0, 1]],
            -1.0,
            1.0,
            array![[0.0], [0.0]],
            array![[0.0], [f64::NAN]]
        ),
        Err(TrussError::InvalidInput(_))
    ));
    assert!(matches!(
        TrussModel::new(
            array![[0.0], [1.0]],
            array![[0, 2]],
            1.0,
            1.0,
            array![[0.0], [0.0]],
            array![[0.0], [f64::NAN]]
        ),
        Err(TrussError::InvalidInput(_))
    ));
    let overflow = supported_bar(1.0, 0.0)
        .with_properties_and_loads(f64::MAX, 2.0, array![[0.0], [1.0]])
        .unwrap();
    assert!(matches!(
        analyze_truss(&overflow, None),
        Err(TrussError::Numerical(_))
    ));
}

/// Compare rigid braced lattices, including nearly unloaded bars, against an independent small dense solve.
#[test]
fn braced_lattices_accept_zero_force_bars_and_match_independent_equilibrium() {
    for (columns, rows, pin_and_roller) in [(3, 3, false), (3, 2, true)] {
        let nodes = columns * rows;
        let positions = Array2::from_shape_fn((nodes, 2), |(node, axis)| {
            if axis == 0 {
                (node % columns) as f64
            } else {
                (node / columns) as f64
            }
        });
        let mut pairs = Vec::new();
        for y in 0..rows {
            for x in 0..columns {
                let node = y * columns + x;
                if x + 1 < columns {
                    pairs.extend([node, node + 1]);
                }
                if y + 1 < rows {
                    pairs.extend([node, node + columns]);
                }
                if x + 1 < columns && y + 1 < rows {
                    pairs.extend([node, node + columns + 1]);
                }
            }
        }
        let connectivity = Array2::from_shape_vec((pairs.len() / 2, 2), pairs).unwrap();
        let mut supports = Array2::from_elem((nodes, 2), f64::NAN);
        if pin_and_roller {
            supports[[0, 0]] = 0.0;
            supports[[0, 1]] = 0.0;
            supports[[columns - 1, 1]] = 0.0;
        } else {
            for y in 0..rows {
                supports[[y * columns, 0]] = 0.0;
                supports[[y * columns, 1]] = 0.0;
            }
        }
        let mut forces = Array2::zeros((nodes, 2));
        forces[[nodes - 1, 1]] = -1.0;
        let model = TrussModel::new(positions, connectivity, 1.0, 1.0, forces, supports).unwrap();
        let response = analyze_truss(&model, None).unwrap();
        let mut stiffness = DMatrix::<f64>::zeros(2 * nodes, 2 * nodes);
        // This oracle assembles the full matrix independently and uses dense LU with pivoting.
        for pair in model.connectivity().rows() {
            let dx = model.node_positions()[[pair[1], 0]] - model.node_positions()[[pair[0], 0]];
            let dy = model.node_positions()[[pair[1], 1]] - model.node_positions()[[pair[0], 1]];
            let length = (dx * dx + dy * dy).sqrt();
            let projection = [-dx / length, -dy / length, dx / length, dy / length];
            let dofs = [2 * pair[0], 2 * pair[0] + 1, 2 * pair[1], 2 * pair[1] + 1];
            for row in 0..4 {
                for column in 0..4 {
                    stiffness[(dofs[row], dofs[column])] +=
                        projection[row] * projection[column] / length;
                }
            }
        }
        let free: Vec<usize> = model
            .prescribed_displacements()
            .iter()
            .enumerate()
            .filter_map(|(index, value)| value.is_nan().then_some(index))
            .collect();
        let reduced = DMatrix::from_fn(free.len(), free.len(), |row, column| {
            stiffness[(free[row], free[column])]
        });
        let rhs = DVector::from_fn(free.len(), |row, _| {
            model.node_forces()[[free[row] / 2, free[row] % 2]]
        });
        let reference = reduced
            .lu()
            .solve(&rhs)
            .expect("small rigid reference lattice");
        for (index, global) in free.iter().copied().enumerate() {
            close(
                response.displacements[[global / 2, global % 2]],
                reference[index],
                1e-11,
            );
        }
        assert!(response.equilibrium_backward_error <= 1e-12);
        close(response.reactions.column(1).sum(), 1.0, 1e-12);
    }
}
