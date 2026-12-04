//! Combined bar-property and movable-node evaluator: material functions and local buckling ratio.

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

/// Interpolate `values` linearly over `moduli`; a modulus outside the table gives NaN.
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

/// Return the function of a reference material value: constant, table relation, or `None` for `null`.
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

/// Return the material property of a reference value, as a function when `as_function` is true.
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

/// Run a reference case with diagnostics, as functions when `as_function` is true.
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

/// The four-bar and two-bar reference cases reproduce DesignOptPy, with fixed numbers as values and as functions.
#[test]
fn movable_node_bar_properties_match_the_reference_vector() {
    // Case name, rejected row, and its reason. A row that only a material-function value rejects has its own reason.
    let expected_reasons = [
        (
            "4-bar modulus outside the material table under reject",
            0,
            "a material function value is not positive and finite",
        ),
        (
            "4-bar constant material",
            2,
            "a tube property is nonpositive or its wall exceeds its outer radius",
        ),
    ];
    let mut checked = [false; 2];
    let vector = reference_vector("G282-movable-node-bar-properties.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        for as_function in [false, true] {
            let result = run_case(case, as_function);
            assert_case(case, &result, &format!("{name} (functions: {as_function})"));
            let Ok(result) = result else { continue };
            for (index, (case_name, sample, expected)) in expected_reasons.iter().enumerate() {
                if name == *case_name {
                    assert_eq!(reason(&result, *sample), Some(*expected), "{name}");
                    checked[index] = true;
                }
            }
        }
    }
    // A renamed or removed case must not skip its reason check without a failure.
    assert_eq!(
        checked, [true; 2],
        "every case with an expected reason must exist and succeed"
    );
}

/// The one-bar and 12-bar reference cases give the local buckling ratios after the Euler ratios.
#[test]
fn local_buckling_matches_the_reference_vector() {
    // Ratio `max(-stress, 0)/(E/sqrt(3*(1-nu*nu))*(t/r))`, with the outer radius `r`.
    // For the one bar, the local critical stress is `100/sqrt(3*0.75)*0.1 = 20/3`.
    let vector = reference_vector("G281-local-buckling-ratio.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        for as_function in [false, true] {
            let result = run_case(case, as_function);
            assert_case(case, &result, &format!("{name} (functions: {as_function})"));
        }
    }
}

/// Without movable coordinates or a Poisson ratio, the combined evaluator equals the fixed-material evaluator.
#[test]
fn fixed_geometry_equals_the_fixed_material_evaluator() {
    let definition = two_bar_definition(-60_000.0).unwrap();
    // The third row has a wall thicker than its radius, so it checks the rejected-row output.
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

/// Return the four-bar rows 0 (evaluated) and 2 (bar 1 wall thicker than its radius).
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

/// A mechanism row is rejected alone with its solve reason, and the other rows keep their responses.
#[test]
fn mechanism_rows_are_rejected_alone() {
    let definition = truss_topology(TrussTopologyName::FourBarPlanar).definition;
    let (row_0, _) = four_bar_rows();
    // Node 1 at (1.5, 1.0) puts bars 1 and 2 on one line through node 2: a mechanism.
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

/// A Poisson ratio of one is an input error when fixed or in an evaluated row, but not in a rejected row.
#[test]
fn invalid_poisson_ratio_is_an_input_error_only_for_evaluated_rows() {
    let definition = truss_topology(TrussTopologyName::FourBarPlanar).definition;
    let mut material = TubeMaterial::new(7850.0, 250e6);
    material.poisson_ratio = Some(MaterialProperty::from(1.0));
    // A fixed value is a model parameter, so it fails even for an empty batch.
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
    // The wall of row 2 rejects the row before the local buckling check.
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

/// An empty batch calls no material callback and keeps the column widths, with and without movable nodes.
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
        // `2 + 3n` performance columns with a Poisson ratio; `n` geometry, `n` material, and one
        // structural physical feasibility column.
        assert_eq!(result.performance.dim(), (0, 2 + 3 * elements));
        assert_eq!(result.physical_feasibility.dim(), (0, 2 * elements + 1));
    }
}

/// Each material function is called once per nonempty batch, and an undefined value is an error only in a valid row.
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
    // Under `Raise`, the zero modulus rejects its row by itself, so its NaN material values raise nothing.
    assert_eq!(
        result.physical_feasibility.column(4).to_vec(),
        [f64::NEG_INFINITY, f64::INFINITY]
    );
    // A modulus of 30e9 is below the table, in a row with valid design values.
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
