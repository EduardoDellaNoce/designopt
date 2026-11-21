//! Protect the combined bar-property and movable-node evaluator, its material functions, and its local buckling ratio.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "fixtures/reference_vectors.rs"]
mod reference_vectors;

use std::cell::RefCell;

use designopt_truss::{
    MaterialFeasibilityEstimator, MaterialProperty, ModulusFunction, NonfiniteMaterialPolicy,
    TrussAnalysisResult, TrussApplicationDefinition, TrussError, TrussEvaluationOptions,
    TrussMappingResult, TrussTopologyName, TubeMaterial,
    evaluate_truss_bar_properties_fixed_material_with_options,
    evaluate_truss_bar_properties_movable_nodes,
    evaluate_truss_bar_properties_movable_nodes_with_options, prescribed_displacements_from_mask,
    truss_topology, two_bar_definition,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use reference_vectors::{
    assert_matrix_close, boolean_matrix, index_matrix, matrix, numbers, reference_vector,
};
use serde_json::Value;

/// Young's moduli of the illustrative material table: magnesium, aluminium, titanium, and steel.
const TABLE_MODULUS: [f64; 4] = [45e9, 70e9, 116e9, 200e9];
/// Densities of the material table.
const TABLE_DENSITY: [f64; 4] = [1740.0, 2700.0, 4500.0, 7850.0];
/// Yield strengths of the material table.
const TABLE_YIELD_STRENGTH: [f64; 4] = [200e6, 110e6, 1200e6, 250e6];
/// Poisson ratios of the material table.
const TABLE_POISSON_RATIO: [f64; 4] = [0.35, 0.33, 0.32, 0.30];

/// Interpolate `values` linearly over `moduli` for every entry of the modulus matrix.
/// A modulus outside the table gives NaN. A modulus at a table point gives the table value exactly.
fn table_values(moduli: &[f64], values: &[f64], modulus: ArrayView2<'_, f64>) -> Array2<f64> {
    let last = moduli.len() - 1;
    modulus.mapv(|modulus| {
        if !(moduli[0] <= modulus && modulus <= moduli[last]) {
            return f64::NAN;
        }
        if modulus == moduli[last] {
            return values[last];
        }
        let k = moduli
            .windows(2)
            .position(|pair| pair[0] <= modulus && modulus < pair[1])
            .expect("modulus inside the table");
        let slope = (values[k + 1] - values[k]) / (moduli[k + 1] - moduli[k]);
        slope * (modulus - moduli[k]) + values[k]
    })
}

/// Return the function form of a reference material value: a constant for a number, the table
/// relation for `{"table": ...}`, or `None` for `null` (no Poisson ratio).
fn function_of(value: &Value) -> Option<Box<dyn ModulusFunction>> {
    if value.is_null() {
        return None;
    }
    if let Some(number) = value.as_f64() {
        return Some(Box::new(
            move |modulus: ArrayView2<'_, f64>| -> TrussAnalysisResult<Array2<f64>> {
                Ok(Array2::from_elem(modulus.dim(), number))
            },
        ));
    }
    let moduli = numbers(&value["table"]["young_modulus"]);
    let values = numbers(&value["table"]["values"]);
    Some(Box::new(
        move |modulus: ArrayView2<'_, f64>| -> TrussAnalysisResult<Array2<f64>> {
            Ok(table_values(&moduli, &values, modulus))
        },
    ))
}

/// Return the material property of a reference value: the fixed number unless `as_function`, else
/// the function of `function_of`. `None` when the value is absent.
fn property<'a>(
    value: &Value,
    function: &'a mut Option<Box<dyn ModulusFunction>>,
    as_function: bool,
) -> Option<MaterialProperty<'a>> {
    let function = function.as_mut()?;
    match value.as_f64() {
        Some(number) if !as_function => Some(MaterialProperty::from(number)),
        _ => Some(MaterialProperty::OfModulus(function.as_mut())),
    }
}

/// Build the definition of a reference case: a catalogue topology or an inline definition.
fn case_definition(case: &Value) -> TrussApplicationDefinition {
    if let Some(name) = case["topology"].as_str() {
        return truss_topology(TrussTopologyName::from_name(name).unwrap()).definition;
    }
    let inline = &case["definition"];
    TrussApplicationDefinition::new(
        matrix(&inline["node_positions"]),
        prescribed_displacements_from_mask(boolean_matrix(&inline["fixed_coordinates"]).view()),
        matrix(&inline["node_forces"]),
        index_matrix(&inline["connectivity"]),
    )
    .unwrap()
}

/// Run a reference case with diagnostics. `as_function` passes fixed numbers as constant functions.
fn run_case(case: &Value, as_function: bool) -> TrussAnalysisResult<TrussMappingResult> {
    let definition = case_definition(case);
    let designs = matrix(&case["designs"]);
    let options = TrussEvaluationOptions {
        keep_diagnostics: true,
        nonfinite_material_policy: NonfiniteMaterialPolicy::from_name(
            case["nonfinite_material_policy"].as_str().unwrap(),
        )
        .unwrap(),
        ..Default::default()
    };
    let mut density = function_of(&case["density"]);
    let mut yield_strength = function_of(&case["yield_strength"]);
    let mut poisson_ratio = function_of(&case["poisson_ratio"]);
    let mut material = TubeMaterial {
        density: property(&case["density"], &mut density, as_function).unwrap(),
        yield_strength: property(&case["yield_strength"], &mut yield_strength, as_function)
            .unwrap(),
        poisson_ratio: property(&case["poisson_ratio"], &mut poisson_ratio, as_function),
    };
    evaluate_truss_bar_properties_movable_nodes_with_options(
        designs.view(),
        &definition,
        &mut material,
        None,
        &options,
    )
}

/// Assert that a reference case gives its stored outputs, or an input error for an error case.
/// Tolerance: relative `1e-9` and absolute `1e-15` for finite values; infinities exact.
fn assert_case(case: &Value, result: &TrussAnalysisResult<TrussMappingResult>, context: &str) {
    if case.get("error").is_some() {
        assert!(
            matches!(result, Err(TrussError::InvalidInput(_))),
            "{context}: {result:?}"
        );
        return;
    }
    let result = result.as_ref().unwrap();
    for (actual, key) in [
        (&result.performance, "performance"),
        (&result.physical_feasibility, "physical_feasibility"),
    ] {
        assert_matrix_close(
            actual.view(),
            matrix(&case[key]).view(),
            1e-9,
            1e-15,
            &format!("{context} {key}"),
        );
    }
    let metadata: Vec<&str> = case["metadata"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    assert_eq!(result.performance_names, metadata, "{context}");
}

/// Return the retained rejection reason of one row.
fn reason(result: &TrussMappingResult, sample: usize) -> Option<&str> {
    result.diagnostics.as_ref().unwrap().rejection_reasons[sample].as_deref()
}

/// The reference cases of the four-bar truss and the two-bar truss reproduce the DesignOptPy
/// outputs, with fixed numbers both as fixed values and as constant functions: evaluated rows,
/// rejected walls and radii, the interpolated material table, a modulus outside the table under
/// `Reject` (rejected) and under `Raise` (input error), a mechanism row, and fixed geometry without
/// a Poisson ratio. A row that only a material-function value rejects has its own reason.
/// Tolerance: relative `1e-9`, absolute `1e-15`; infinities exact.
///
/// Regression: wrong column order, wrong coordinate fill order, a rejected row that is solved, an
/// undefined material that passes silently, or a NaN material value that is solved and then fails.
#[test]
fn movable_node_bar_properties_match_the_reference_vector() {
    let vector = reference_vector("G282-movable-node-bar-properties.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        for as_function in [false, true] {
            let result = run_case(case, as_function);
            assert_case(case, &result, &format!("{name} (functions: {as_function})"));
            let Ok(result) = result else { continue };
            if name == "4-bar modulus outside the material table under reject" {
                assert_eq!(
                    reason(&result, 0),
                    Some("a material function value is not positive and finite")
                );
            }
            if name == "4-bar constant material" {
                assert_eq!(
                    reason(&result, 2),
                    Some("a tube property is nonpositive or its wall exceeds its outer radius")
                );
            }
        }
    }
}

/// The one-bar cases in compression and tension and the 12-bar spatial truss at its start give the
/// reference local buckling ratios `max(-stress, 0)/(E/sqrt(3*(1-nu*nu))*(t/r))` after the Euler
/// ratios. For the one bar, the local critical stress is `100/sqrt(3*0.75)*0.1 = 20/3`.
/// Tolerance: relative `1e-9`, absolute `1e-15`.
///
/// Regression: the mean instead of the outer radius, a missing square root, tension counted as
/// demand, or the names out of step with the columns.
#[test]
fn local_buckling_matches_the_reference_vector() {
    let vector = reference_vector("G281-local-buckling-ratio.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        for as_function in [false, true] {
            let result = run_case(case, as_function);
            assert_case(case, &result, &format!("{name} (functions: {as_function})"));
        }
    }
}

/// Without movable coordinates, fixed density and yield strength, and no Poisson ratio, the combined
/// evaluator returns exactly the result of the fixed-material tube evaluator: performance, physical
/// feasibility, names, and rejection reasons. A third row with a wall thicker than its radius checks
/// the rejected-row output.
///
/// Regression: the two tube evaluators drifting apart.
#[test]
fn fixed_geometry_equals_the_fixed_material_evaluator() {
    let definition = two_bar_definition(-60_000.0).unwrap();
    let designs = array![
        [0.03, 0.003, 210e9, 0.03, 0.003, 210e9],
        [0.05, 0.004, 70e9, 0.02, 0.002, 200e9],
        [0.03, 0.04, 210e9, 0.03, 0.003, 210e9],
    ];
    let options = TrussEvaluationOptions {
        keep_diagnostics: true,
        ..Default::default()
    };
    let combined = evaluate_truss_bar_properties_movable_nodes_with_options(
        designs.view(),
        &definition,
        &mut TubeMaterial::new(7850.0, 250e6),
        None,
        &options,
    )
    .unwrap();
    let fixed = evaluate_truss_bar_properties_fixed_material_with_options(
        designs.view(),
        &definition,
        7850.0,
        250e6,
        None,
        &options,
    )
    .unwrap();
    assert_eq!(combined.performance, fixed.performance);
    assert_eq!(combined.physical_feasibility, fixed.physical_feasibility);
    assert_eq!(combined.performance_names, fixed.performance_names);
    assert_eq!(
        combined.diagnostics.unwrap().rejection_reasons,
        fixed.diagnostics.unwrap().rejection_reasons
    );
}

/// Return the reference rows 0 (evaluated) and 2 (wall thicker than its radius in bar 1) of the
/// four-bar truss: steel tubes and the movable node at (1, 0.5).
fn four_bar_rows() -> (Vec<f64>, Vec<f64>) {
    let tube = [0.03, 0.003, 210e9];
    let row_0: Vec<f64> = tube.repeat(4).into_iter().chain([1.0, 0.5]).collect();
    let mut row_2 = row_0.clone();
    row_2[4] = 0.04;
    (row_0, row_2)
}

/// Return design rows as a matrix.
fn rows(rows: &[&[f64]], columns: usize) -> Array2<f64> {
    Array2::from_shape_vec(
        (rows.len(), columns),
        rows.iter().flat_map(|row| row.iter().copied()).collect(),
    )
    .unwrap()
}

/// With node 1 at (1.5, 1.0), bars 1 and 2 lie on one line through node 2, so the geometry is a
/// mechanism. Only that row is rejected, with the reason of its rejected solve; row 0 keeps its
/// evaluated responses.
///
/// Regression: one mechanism aborting the batch of a solution space study.
#[test]
fn mechanism_rows_are_rejected_alone() {
    let definition = truss_topology(TrussTopologyName::FourBarPlanar).definition;
    let (row_0, _) = four_bar_rows();
    let mut mechanism = row_0.clone();
    mechanism[12..].copy_from_slice(&[1.5, 1.0]);
    let mut material = TubeMaterial::new(7850.0, 250e6);
    material.poisson_ratio = Some(MaterialProperty::from(0.3));
    let result = evaluate_truss_bar_properties_movable_nodes_with_options(
        rows(&[&row_0, &mechanism], 14).view(),
        &definition,
        &mut material,
        None,
        &TrussEvaluationOptions {
            keep_diagnostics: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        result
            .performance
            .row(0)
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(
        result
            .performance
            .row(1)
            .iter()
            .all(|value| *value == f64::INFINITY)
    );
    assert_eq!(
        result.physical_feasibility.column(4).to_vec(),
        [f64::NEG_INFINITY, f64::INFINITY]
    );
    let mechanism_reason = reason(&result, 1).unwrap();
    assert!(!mechanism_reason.contains("material function") && !mechanism_reason.contains("tube"));
}

/// A fixed Poisson ratio of one is an invalid model parameter, so it is an input error even for an
/// empty batch. A Poisson-ratio function that returns one is an input error for a row that reaches the
/// local buckling check, and is not checked for a row that its wall rejects.
///
/// Regression: a Poisson check that aborts batches of rejected rows, or a missing check.
#[test]
fn invalid_poisson_ratio_is_an_input_error_only_for_evaluated_rows() {
    let definition = truss_topology(TrussTopologyName::FourBarPlanar).definition;
    let mut material = TubeMaterial::new(7850.0, 250e6);
    material.poisson_ratio = Some(MaterialProperty::from(1.0));
    assert!(matches!(
        evaluate_truss_bar_properties_movable_nodes(
            Array2::zeros((0, 14)).view(),
            &definition,
            &mut material,
            None
        ),
        Err(TrussError::InvalidInput(ref message)) if message.contains("poisson_ratio")
    ));
    let mut unit_ratio = |modulus: ArrayView2<'_, f64>| -> TrussAnalysisResult<Array2<f64>> {
        Ok(Array2::ones(modulus.dim()))
    };
    let (row_0, row_2) = four_bar_rows();
    let mut material = TubeMaterial::new(7850.0, 250e6);
    material.poisson_ratio = Some(MaterialProperty::OfModulus(&mut unit_ratio));
    assert!(matches!(
        evaluate_truss_bar_properties_movable_nodes(
            rows(&[&row_0], 14).view(),
            &definition,
            &mut material,
            None
        ),
        Err(TrussError::InvalidInput(ref message)) if message.contains("poisson_ratio")
    ));
    let rejected = evaluate_truss_bar_properties_movable_nodes(
        rows(&[&row_2], 14).view(),
        &definition,
        &mut material,
        None,
    )
    .unwrap();
    assert!(
        rejected
            .performance
            .iter()
            .all(|value| *value == f64::INFINITY)
    );
    assert_eq!(rejected.physical_feasibility[[0, 4]], f64::INFINITY);
}

/// A batch material model that counts its batch calls and fails on a per-row call.
struct CountingBatch {
    calls: usize,
}

impl MaterialFeasibilityEstimator for CountingBatch {
    /// Fail, because the tube evaluators must use the batch method of this model.
    fn estimate(
        &mut self,
        _modulus: ArrayView1<'_, f64>,
        _density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        Err(TrussError::Numerical("row call".into()))
    }

    /// Count the call and return satisfied deficits of minus one.
    fn estimate_batch(
        &mut self,
        modulus: ArrayView2<'_, f64>,
        _density: ArrayView2<'_, f64>,
    ) -> TrussAnalysisResult<Array2<f64>> {
        self.calls += 1;
        Ok(Array2::from_elem(modulus.dim(), -1.0))
    }
}

/// An empty batch calls no material function and no estimator, with and without movable
/// coordinates: the four-bar truss (14 design columns) and the two-bar truss (6 design columns).
/// The result keeps the widths of the layout: `2 + 3n` performance columns with a Poisson ratio and
/// `n` geometry, `n` material, and one structural physical feasibility column.
///
/// Regression: a callback called with a `(0, n)` matrix, or the material-score columns lost from
/// an empty result.
#[test]
fn empty_batch_calls_no_material_callback() {
    for (definition, elements, columns) in [
        (
            truss_topology(TrussTopologyName::FourBarPlanar).definition,
            4,
            14,
        ),
        (two_bar_definition(-60_000.0).unwrap(), 2, 6),
    ] {
        let calls = RefCell::new(0);
        let mut counted = |modulus: ArrayView2<'_, f64>| -> TrussAnalysisResult<Array2<f64>> {
            *calls.borrow_mut() += 1;
            Ok(Array2::from_elem(modulus.dim(), 0.3))
        };
        // The closure holds only a shared reference to the cell, so every copy counts into it.
        let (mut density, mut yield_strength) = (counted, counted);
        let mut material = TubeMaterial {
            density: MaterialProperty::OfModulus(&mut density),
            yield_strength: MaterialProperty::OfModulus(&mut yield_strength),
            poisson_ratio: Some(MaterialProperty::OfModulus(&mut counted)),
        };
        let mut estimator = CountingBatch { calls: 0 };
        let result = evaluate_truss_bar_properties_movable_nodes(
            Array2::zeros((0, columns)).view(),
            &definition,
            &mut material,
            Some(&mut estimator),
        )
        .unwrap();
        assert_eq!(*calls.borrow(), 0);
        assert_eq!(estimator.calls, 0);
        assert_eq!(result.performance.dim(), (0, 2 + 3 * elements));
        assert_eq!(result.physical_feasibility.dim(), (0, 2 * elements + 1));
    }
}

/// The three table relations are called once each per nonempty batch, in the order density, yield
/// strength, Poisson ratio. Under `Raise`, a zero modulus rejects its row by itself, so its NaN
/// material values raise nothing; a modulus of 30e9 below the table in a row with valid design
/// values is an input error.
///
/// Regression: per-row calls, a zero modulus bound that aborts the batch, or an undefined material
/// that passes silently.
#[test]
fn material_functions_are_called_once_per_nonempty_batch() {
    let definition = truss_topology(TrussTopologyName::FourBarPlanar).definition;
    let row = |first_modulus: f64| -> Vec<f64> {
        let mut values: Vec<f64> = [0.03, 0.003, 116e9]
            .repeat(4)
            .into_iter()
            .chain([1.0, 0.5])
            .collect();
        values[2] = first_modulus;
        values
    };
    let (row_116, row_zero, row_30) = (row(116e9), row(0.0), row(30e9));
    let calls = RefCell::new(Vec::new());
    let counted = |name: &'static str, values: [f64; 4]| {
        let calls = &calls;
        move |modulus: ArrayView2<'_, f64>| -> TrussAnalysisResult<Array2<f64>> {
            calls.borrow_mut().push(name);
            Ok(table_values(&TABLE_MODULUS, &values, modulus))
        }
    };
    let mut density = counted("density", TABLE_DENSITY);
    let mut yield_strength = counted("yield_strength", TABLE_YIELD_STRENGTH);
    let mut poisson_ratio = counted("poisson_ratio", TABLE_POISSON_RATIO);
    let mut material = TubeMaterial {
        density: MaterialProperty::OfModulus(&mut density),
        yield_strength: MaterialProperty::OfModulus(&mut yield_strength),
        poisson_ratio: Some(MaterialProperty::OfModulus(&mut poisson_ratio)),
    };
    let result = evaluate_truss_bar_properties_movable_nodes(
        rows(&[&row_116, &row_zero], 14).view(),
        &definition,
        &mut material,
        None,
    )
    .unwrap();
    assert_eq!(
        *calls.borrow(),
        ["density", "yield_strength", "poisson_ratio"]
    );
    assert_eq!(
        result.physical_feasibility.column(4).to_vec(),
        [f64::NEG_INFINITY, f64::INFINITY]
    );
    assert!(matches!(
        evaluate_truss_bar_properties_movable_nodes(
            rows(&[&row_116, &row_30], 14).view(),
            &definition,
            &mut material,
            None
        ),
        Err(TrussError::InvalidInput(ref message)) if message == "density function must return finite values"
    ));
}
