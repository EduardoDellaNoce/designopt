//! Protect the nonfinite material policy of the tube evaluators with the DesignOptPy reference vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "fixtures/reference_vectors.rs"]
mod reference_vectors;

use designopt_truss::{
    MaterialFeasibilityEstimator, NonfiniteMaterialPolicy, TrussAnalysisResult, TrussError,
    TrussEvaluationOptions, TrussMappingResult, evaluate_truss_bar_properties,
    evaluate_truss_bar_properties_fixed_material_with_options,
    evaluate_truss_bar_properties_with_options, two_bar_definition,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use reference_vectors::{assert_matrix_close, matrix, number, reference_vector};
use serde_json::Value;

/// A batch material model that returns stored scores and fails on a per-row call.
struct StoredScores {
    scores: Array2<f64>,
}

impl MaterialFeasibilityEstimator for StoredScores {
    /// Fail, because the tube evaluators must use the batch method of this model.
    fn estimate(
        &mut self,
        _modulus: ArrayView1<'_, f64>,
        _density: ArrayView1<'_, f64>,
    ) -> TrussAnalysisResult<Array1<f64>> {
        Err(TrussError::Numerical("row call".into()))
    }

    /// Return the stored sample-by-element scores.
    fn estimate_batch(
        &mut self,
        _modulus: ArrayView2<'_, f64>,
        _density: ArrayView2<'_, f64>,
    ) -> TrussAnalysisResult<Array2<f64>> {
        Ok(self.scores.clone())
    }
}

/// Run the evaluator that a reference case names with one estimator and the given options.
fn evaluate_case(
    case: &Value,
    estimator: &mut dyn MaterialFeasibilityEstimator,
    options: &TrussEvaluationOptions,
) -> TrussMappingResult {
    // `2-bar-planar` is the two-bar teaching definition with its 60 kN load.
    assert_eq!(case["topology"], "2-bar-planar");
    let definition = two_bar_definition(-60_000.0).unwrap();
    let designs = matrix(&case["designs"]);
    match case["evaluator"].as_str().unwrap() {
        "evaluate_truss_bar_properties" => evaluate_truss_bar_properties_with_options(
            designs.view(),
            &definition,
            Some(estimator),
            options,
        ),
        "evaluate_truss_bar_properties_fixed_material" => {
            evaluate_truss_bar_properties_fixed_material_with_options(
                designs.view(),
                &definition,
                number(&case["density"]),
                number(&case["yield_strength"]),
                Some(estimator),
                options,
            )
        }
        other => panic!("unknown evaluator {other}"),
    }
    .unwrap()
}

/// Under `Reject`, both tube evaluators and both estimator forms reproduce the reference rows: NaN
/// and positive infinity become a positive-infinite material deficit, negative infinity stays, and
/// the structural responses of the valid rows stay finite. The third row has a wall thicker than its
/// radius, so it is rejected whatever its scores are. Tolerance: deficits exact; performance relative
/// `1e-9`; infinities exact.
///
/// Regression: a nonfinite score aborting the batch, NaN stored in a deficit, or a score gating the solve.
#[test]
fn reject_policy_matches_the_reference_vector() {
    let vector = reference_vector("G246-nonfinite-material-policy.json");
    let options = TrussEvaluationOptions {
        nonfinite_material_policy: NonfiniteMaterialPolicy::from_name("reject").unwrap(),
        ..Default::default()
    };
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        assert_eq!(case["nonfinite_material_policy"], "reject");
        let scores = matrix(&case["material_feasibility_scores"]);
        let mut row = 0;
        let mut per_row = |_modulus: ArrayView1<'_, f64>, _density: ArrayView1<'_, f64>| {
            let returned = scores.row(row).to_owned();
            row += 1;
            Ok(returned)
        };
        let mut batch = StoredScores {
            scores: scores.clone(),
        };
        let results = [
            evaluate_case(case, &mut per_row, &options),
            evaluate_case(case, &mut batch, &options),
        ];
        for result in &results {
            assert_matrix_close(
                result.physical_feasibility.view(),
                matrix(&case["physical_feasibility"]).view(),
                0.0,
                0.0,
                name,
            );
            assert_matrix_close(
                result.performance.view(),
                matrix(&case["performance"]).view(),
                1e-9,
                0.0,
                name,
            );
            let metadata: Vec<&str> = case["metadata"]
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item.as_str().unwrap())
                .collect();
            assert_eq!(result.performance_names, metadata, "{name}");
        }
    }
}

/// The default policy `Raise` returns an input error for a nonfinite deficit from a per-row closure
/// and from a batch estimator. The policy names round-trip, and other text is an input error.
///
/// Regression: the trait change dropping the finiteness check, or a silent change of the default.
#[test]
fn raise_policy_returns_an_input_error_for_any_estimator_form() {
    let definition = two_bar_definition(-60_000.0).unwrap();
    let designs = array![[
        0.03, 0.003, 210e9, 7850.0, 250e6, 0.03, 0.003, 210e9, 7850.0, 250e6
    ]];
    let mut per_row = |_modulus: ArrayView1<'_, f64>, _density: ArrayView1<'_, f64>| {
        Ok(array![f64::NAN, f64::NEG_INFINITY])
    };
    let mut batch = StoredScores {
        scores: array![[f64::INFINITY, -0.5]],
    };
    for estimator in [
        &mut per_row as &mut dyn MaterialFeasibilityEstimator,
        &mut batch,
    ] {
        assert!(matches!(
            evaluate_truss_bar_properties(designs.view(), &definition, Some(estimator)),
            Err(TrussError::InvalidInput(_))
        ));
    }
    for policy in [
        NonfiniteMaterialPolicy::Raise,
        NonfiniteMaterialPolicy::Reject,
    ] {
        assert_eq!(
            NonfiniteMaterialPolicy::from_name(policy.name()).unwrap(),
            policy
        );
    }
    assert!(matches!(
        NonfiniteMaterialPolicy::from_name("ignore"),
        Err(TrussError::InvalidInput(_))
    ));
}
