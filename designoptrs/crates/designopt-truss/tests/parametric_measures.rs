//! Protect parametric engineering measures and independent physical rejection signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::PI;

use designopt_truss::{
    MaterialFeasibilityEstimator, MovableNodeProperties, TrussAnalysisResult,
    TrussApplicationDefinition, TrussError, TrussEvaluationOptions, evaluate_movable_node_truss,
    evaluate_movable_node_truss_with_options, evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material, evaluate_truss_bar_properties_with_options,
    two_bar_definition,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice, array};

/// Require agreement relative to a finite expected engineering value.
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
        "actual={actual}, expected={expected}"
    );
}

/// Return a unit axial bar under force ten, optionally leaving its second coordinate movable.
fn axial_definition(movable: bool) -> TrussApplicationDefinition {
    TrussApplicationDefinition::new(
        array![[0.0], [if movable { f64::NAN } else { 1.0 }]],
        array![[0.0], [f64::NAN]],
        array![[0.0], [10.0]],
        array![[0, 1]],
    )
    .unwrap()
}

/// Verify area, inertia, mass, stress-to-yield demand, and exact solid-bar acceptance.
#[test]
fn tube_measures_follow_section_formulas_and_material_changes() {
    let definition = axial_definition(false);
    let designs = array![[0.2, 0.05, 100.0, 3.0, 50.0], [0.2, 0.2, 200.0, 4.0, 40.0]];
    let result = evaluate_truss_bar_properties_with_options(
        designs.view(),
        &definition,
        None,
        &TrussEvaluationOptions {
            keep_diagnostics: true,
        },
    )
    .unwrap();
    for sample in 0..2 {
        let radius = designs[[sample, 0]];
        let thickness = designs[[sample, 1]];
        let area = PI * thickness * (2.0 * radius - thickness);
        close(
            result.performance[[sample, 0]],
            10.0 / (area * designs[[sample, 2]]),
        );
        close(result.performance[[sample, 1]], area * designs[[sample, 3]]);
        close(
            result.performance[[sample, 2]],
            10.0 / (area * designs[[sample, 4]]),
        );
        close(result.performance[[sample, 3]], 0.0);
        assert_eq!(result.physical_feasibility[[sample, 1]], f64::NEG_INFINITY);
    }
    assert_eq!(result.performance_names[2], "stress_to_yield_ratio[0]");
    assert!(
        result
            .diagnostics
            .unwrap()
            .responses
            .iter()
            .all(Option::is_some)
    );
}

/// Keep physical wall rejection independent of performance limits and still evaluate all material callbacks.
#[test]
fn invalid_tube_rows_reject_and_material_conditions_still_run() {
    let definition = axial_definition(false);
    let designs = array![[0.2, 0.3, 100.0, 3.0, 50.0], [0.2, 0.05, 100.0, 4.0, 50.0]];
    let mut calls = 0;
    let mut material = |_modulus: ArrayView1<'_, f64>, density: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(density.mapv(|value| value - 3.5))
    };
    let result =
        evaluate_truss_bar_properties(designs.view(), &definition, Some(&mut material)).unwrap();
    assert_eq!(calls, 2);
    assert!(
        result
            .performance
            .row(0)
            .iter()
            .all(|value| *value == f64::INFINITY)
    );
    assert!(result.physical_feasibility[[0, 0]] > 0.0);
    assert_eq!(result.physical_feasibility[[0, 2]], f64::INFINITY);
    close(result.physical_feasibility[[0, 1]], -0.5);
    close(result.physical_feasibility[[1, 1]], 0.5);
    assert_eq!(result.physical_feasibility[[1, 2]], f64::NEG_INFINITY);
}

/// A material model that evaluates every design row in one batch call and counts its calls.
/// `short` makes the batch result one row too short.
struct BatchMaterial {
    batch_calls: usize,
    rows: usize,
    short: bool,
}

impl MaterialFeasibilityEstimator for BatchMaterial {
    /// Fail, because the tube evaluators must use the batch method of this model.
    fn estimate(
        &mut self,
        _modulus: ArrayView1<'_, f64>,
        _density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        Err(TrussError::Numerical("row call".into()))
    }

    /// Return density minus 3.5 for every row, or for all rows but the last when `short` is set.
    fn estimate_batch(
        &mut self,
        _modulus: ArrayView2<'_, f64>,
        density: ArrayView2<'_, f64>,
    ) -> TrussAnalysisResult<Array2<f64>> {
        self.batch_calls += 1;
        self.rows = density.nrows();
        let returned = density.nrows() - usize::from(self.short);
        Ok(density
            .slice_axis(Axis(0), Slice::from(0..returned))
            .mapv(|value| value - 3.5))
    }
}

/// A batch material model gets one call with every row, including rejected rows.
/// A batch result of the wrong shape is an input error, not a set of material deficits.
/// This regression protects the one-call contract that vectorized host models rely on.
#[test]
fn batch_material_model_gets_one_call_with_every_row() {
    let definition = axial_definition(false);
    let designs = array![[0.2, 0.3, 100.0, 3.0, 50.0], [0.2, 0.05, 100.0, 4.0, 50.0]];
    let mut material = BatchMaterial {
        batch_calls: 0,
        rows: 0,
        short: false,
    };
    let result =
        evaluate_truss_bar_properties(designs.view(), &definition, Some(&mut material)).unwrap();
    assert_eq!((material.batch_calls, material.rows), (1, 2));
    close(result.physical_feasibility[[0, 1]], -0.5);
    close(result.physical_feasibility[[1, 1]], 0.5);
    assert_eq!(result.physical_feasibility[[0, 2]], f64::INFINITY);
    material.short = true;
    assert!(matches!(
        evaluate_truss_bar_properties(designs.view(), &definition, Some(&mut material)),
        Err(TrussError::InvalidInput(_))
    ));
}

/// Verify scalar, element-vector, and per-design fixed properties give the intended sample-specific measures.
#[test]
fn fixed_material_properties_broadcast_and_validate_empty_batches() {
    let definition = axial_definition(false);
    let designs = array![[0.2, 0.05, 100.0], [0.2, 0.05, 100.0]];
    let result = evaluate_truss_bar_properties_fixed_material(
        designs.view(),
        &definition,
        array![[3.0], [6.0]],
        array![50.0],
        None,
    )
    .unwrap();
    close(result.performance[[1, 1]], 2.0 * result.performance[[0, 1]]);
    close(result.performance[[1, 2]], result.performance[[0, 2]]);
    let empty = Array2::zeros((0, 3));
    assert!(matches!(
        evaluate_truss_bar_properties_fixed_material(empty.view(), &definition, -1.0, 50.0, None),
        Err(TrussError::InvalidInput(_))
    ));
    let accepted =
        evaluate_truss_bar_properties_fixed_material(empty.view(), &definition, 3.0, 50.0, None)
            .unwrap();
    assert_eq!(accepted.performance.dim(), (0, 4));
    assert_eq!(accepted.physical_feasibility.dim(), (0, 2));
}

/// Reject only collapsed movable rows, retaining accepted length-dependent displacement and mass.
#[test]
fn movable_geometry_rejection_does_not_abort_other_designs() {
    let definition = axial_definition(true);
    let mut properties = MovableNodeProperties::new(2.0, 100.0);
    properties.density = Some(3.0.into());
    properties.moments_of_inertia = Some(0.1.into());
    let result = evaluate_movable_node_truss_with_options(
        array![[1.0], [0.0], [2.0]].view(),
        &definition,
        &properties,
        &TrussEvaluationOptions {
            keep_diagnostics: true,
        },
    )
    .unwrap();
    close(result.performance[[0, 0]], 0.05);
    close(result.performance[[2, 0]], 0.1);
    close(result.performance[[0, 1]], 6.0);
    close(result.performance[[2, 1]], 12.0);
    close(result.performance[[2, 2]], 5.0);
    close(result.performance[[2, 3]], 0.0);
    assert!(
        result
            .performance
            .row(1)
            .iter()
            .all(|value| *value == f64::INFINITY)
    );
    assert_eq!(result.physical_feasibility[[1, 0]], f64::INFINITY);
    assert_eq!(result.physical_feasibility[[2, 0]], f64::NEG_INFINITY);
    assert!(result.diagnostics.unwrap().rejection_reasons[1].is_some());
}

/// Verify movable coordinate order, optional column omission, and compression-only Euler demand.
#[test]
fn movable_coordinates_and_optional_buckling_columns_preserve_mechanical_meaning() {
    let definition = TrussApplicationDefinition::new(
        array![[0.0, f64::NAN], [f64::NAN, 2.0], [f64::NAN, f64::NAN]],
        array![[0.0, 0.0], [0.0, 0.0], [f64::NAN, f64::NAN]],
        array![[0.0, 0.0], [0.0, 0.0], [0.0, -10.0]],
        array![[0, 2], [1, 2]],
    )
    .unwrap();
    let result = evaluate_movable_node_truss_with_options(
        array![[1.0, 3.0, 4.0, 5.0]].view(),
        &definition,
        &MovableNodeProperties::new(1.0, 100.0),
        &TrussEvaluationOptions {
            keep_diagnostics: true,
        },
    )
    .unwrap();
    assert_eq!(result.performance.ncols(), 3);
    assert_eq!(
        result.performance_names,
        vec!["displacement_in_load_direction", "stress[0]", "stress[1]"]
    );
    assert!(result.diagnostics.unwrap().responses[0].is_some());
    let compressive = TrussApplicationDefinition::new(
        array![[0.0], [1.0]],
        array![[0.0], [f64::NAN]],
        array![[0.0], [-10.0]],
        array![[0, 1]],
    )
    .unwrap();
    let mut properties = MovableNodeProperties::new(2.0, 100.0);
    properties.moments_of_inertia = Some(0.1.into());
    let response =
        evaluate_movable_node_truss(Array2::zeros((1, 0)).view(), &compressive, &properties)
            .unwrap();
    close(response.performance[[0, 2]], 10.0 / (PI * PI * 100.0 * 0.1));
}

/// Distinguish shared structural failure, arithmetic overflow, and malformed callback outputs from row rejection.
#[test]
fn invalid_shared_geometry_and_numerical_failures_do_not_become_successful_rows() {
    let definition = two_bar_definition(-60_000.0).unwrap();
    let valid_design = array![[
        0.02, 0.002, 200e9, 7800.0, 250e6, 0.02, 0.002, 200e9, 7800.0, 250e6
    ]];
    let mut bad_callback = |_modulus: ArrayView1<'_, f64>, _density: ArrayView1<'_, f64>| {
        Ok(Array1::from_elem(2, f64::NAN))
    };
    assert!(matches!(
        evaluate_truss_bar_properties(valid_design.view(), &definition, Some(&mut bad_callback)),
        Err(TrussError::InvalidInput(_))
    ));
    let overflow = array![[f64::MAX, 1.0, 100.0, 3.0, 50.0]];
    assert!(matches!(
        evaluate_truss_bar_properties(overflow.view(), &axial_definition(false), None),
        Err(TrussError::Numerical(_))
    ));
    let unstable = TrussApplicationDefinition::new(
        array![[0.0], [1.0]],
        array![[f64::NAN], [f64::NAN]],
        Array2::zeros((2, 1)),
        array![[0, 1]],
    )
    .unwrap();
    assert!(matches!(
        evaluate_truss_bar_properties(
            array![[0.2, 0.05, 100.0, 3.0, 50.0]].view(),
            &unstable,
            None
        ),
        Err(TrussError::DesignRejected(_))
    ));
}

/// Finite impossible design properties reject their rows. Fixed model parameters and nonfinite inputs still raise.
#[test]
fn nonpositive_design_properties_reject_rows_without_aborting_siblings() {
    let definition = axial_definition(false);
    let designs = array![
        [1.0, 1.0, 10.0, 2.0, 10.0],
        [0.0, 1.0, 10.0, 2.0, 10.0],
        [1.0, 1.0, -10.0, 2.0, 10.0],
        [1.0, 1.0, 10.0, 0.0, 10.0]
    ];
    let mut calls = 0;
    let mut material = |_modulus: ArrayView1<'_, f64>, _density: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(array![0.5])
    };
    let result =
        evaluate_truss_bar_properties(designs.view(), &definition, Some(&mut material)).unwrap();
    assert_eq!(calls, 4);
    close(result.performance[[0, 0]], 1.0 / PI);
    close(result.performance[[0, 1]], 2.0 * PI);
    assert_eq!(
        result.physical_feasibility.row(0),
        array![0.0, 0.5, f64::NEG_INFINITY]
    );
    for row in 1..4 {
        assert!(
            result
                .performance
                .row(row)
                .iter()
                .all(|value| *value == f64::INFINITY)
        );
        assert_eq!(
            result.physical_feasibility.row(row),
            array![f64::INFINITY, 0.5, f64::INFINITY]
        );
    }
    let triplets = array![[1.0, 1.0, 10.0], [1.0, 0.0, 10.0]];
    let fixed =
        evaluate_truss_bar_properties_fixed_material(triplets.view(), &definition, 2.0, 10.0, None)
            .unwrap();
    assert!(
        fixed
            .performance
            .row(0)
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(
        fixed
            .performance
            .row(1)
            .iter()
            .all(|value| *value == f64::INFINITY)
    );
    assert!(matches!(
        evaluate_truss_bar_properties_fixed_material(triplets.view(), &definition, 0.0, 10.0, None),
        Err(TrussError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_truss_bar_properties(
            array![[f64::NAN, 1.0, 10.0, 2.0, 10.0]].view(),
            &definition,
            None
        ),
        Err(TrussError::InvalidInput(_))
    ));
}

/// A rejected sibling element cannot hide overflow in the second moment of a valid section.
#[test]
fn section_range_failures_raise_even_in_physically_rejected_rows() {
    let definition = two_bar_definition(-10.0).unwrap();
    let designs = array![[1e155, 1e-155, 10.0, 1.0, 10.0, 1.0, 2.0, 10.0, 1.0, 10.0]];
    let error = evaluate_truss_bar_properties(designs.view(), &definition, None).unwrap_err();
    assert!(
        matches!(error, TrussError::Numerical(ref message) if message.contains("second moment of area"))
    );
    let invalid_material = array![[1e155, 1e-155, -10.0, 1.0, 10.0]];
    let error =
        evaluate_truss_bar_properties(invalid_material.view(), &axial_definition(false), None)
            .unwrap_err();
    assert!(
        matches!(error, TrussError::Numerical(ref message) if message.contains("second moment of area"))
    );
}

/// Scaling loads and modulus together preserves unit displacement at extreme finite load magnitudes.
#[test]
fn load_direction_projection_preserves_extreme_scale_displacement() {
    for scale in [1e-200, 1.0, 1e200] {
        let definition = TrussApplicationDefinition::new(
            array![[0.0], [1.0]],
            array![[0.0], [f64::NAN]],
            array![[0.0], [scale * PI]],
            array![[0, 1]],
        )
        .unwrap();
        let tube = evaluate_truss_bar_properties(
            array![[1.0, 1.0, scale, 1.0, 1.0]].view(),
            &definition,
            None,
        )
        .unwrap();
        close(tube.performance[[0, 0]], 1.0);
        let movable = evaluate_movable_node_truss(
            Array2::zeros((1, 0)).view(),
            &definition,
            &MovableNodeProperties::new(PI, scale),
        )
        .unwrap();
        close(movable.performance[[0, 0]], 1.0);
    }
}
