//! Compare the initial observations of the three scalar model searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::sequential_model::SequentialModelResult;
use designopt_point::workflow::{
    PointProblem, PointSolver, SolverDetails, SolverSelection, WorkflowOptions, solve,
};
use ndarray::{ArrayView1, array};
use serde_json::{Value, json};

fn check_observations<I>(result: &SequentialModelResult<I>, case: &Value) {
    let rows: Vec<_> = result
        .observed_points
        .rows()
        .into_iter()
        .map(|row| row.to_vec())
        .collect();
    assert_eq!(json!(rows), case["observed_points"]);
    assert_eq!(
        json!(result.observed_values.to_vec()),
        case["observed_values"]
    );
    assert_eq!(json!(result.model_fits), case["model_fits"]);
    assert_eq!(json!(result.acquisition_rows), case["acquisition_rows"]);
    assert!(result.budget_exhausted && !result.success);
}

/// Impossible batch and forest sizes must fail before the first objective callback.
#[test]
fn rejects_unaddressable_search_buffers() -> Result<()> {
    use designopt_point::radial_basis_optimization::RadialBasisOptions;
    use designopt_point::random_forest_optimization::RandomForestOptions;
    use designopt_point::tree_parzen_estimator::TreeParzenEstimatorOptions;

    let bounds = PointBounds::new(array![0., 0.], array![1., 1.])?;
    let mut unexpected = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected callback") };
    let mut problem = PointProblem::new(&mut unexpected, bounds, array![0., 0.].view());
    for solver in [
        PointSolver::RadialBasis(RadialBasisOptions {
            candidate_count: usize::MAX,
            ..Default::default()
        }),
        PointSolver::TreeParzenEstimator(TreeParzenEstimatorOptions {
            n_candidates: usize::MAX,
            ..Default::default()
        }),
        PointSolver::RandomForest(RandomForestOptions {
            n_trees: usize::MAX,
            ..Default::default()
        }),
        PointSolver::RandomForest(RandomForestOptions {
            random_candidates: isize::MAX as usize / size_of::<f64>(),
            ..Default::default()
        }),
    ] {
        let result = solve(
            &mut problem,
            SolverSelection::Native(&solver),
            &WorkflowOptions::default(),
        );
        assert!(matches!(
            result,
            Err(designopt_core::DesignOptError::InvalidInput(_))
        ));
    }
    Ok(())
}

/// A shared budget can stop a workflow before any row or partway through the supplied batch.
#[test]
fn startup_observations_match_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G131-observations.json"
    ))
    .unwrap();
    for name in ["radial-basis", "tree-parzen", "random-forest"] {
        let solver = PointSolver::from_name(name).unwrap();
        for case in data["cases"].as_array().unwrap() {
            let bounds = PointBounds::new(array![0.], array![1.])?;
            let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
            let mut problem = PointProblem::new(&mut objective, bounds, array![1.].view());
            problem.initial_design = array![[1.], [0.25], [0.75]];
            problem.evaluation_budget.total =
                Some(case["max_evaluations"].as_u64().unwrap() as usize);
            let result = solve(
                &mut problem,
                SolverSelection::Native(&solver),
                &WorkflowOptions::default(),
            )?;
            assert_eq!(result.status.as_str(), case["status"]);
            assert_eq!(json!(result.point.to_vec()), case["point"]);
            assert_eq!(json!(result.counts.objective), case["objective"]);
            match result.details {
                SolverDetails::RadialBasis(record) if name == "radial-basis" => {
                    check_observations(&record, case)
                }
                SolverDetails::TreeParzenEstimator(record) if name == "tree-parzen" => {
                    check_observations(&record, case)
                }
                SolverDetails::RandomForest(record) if name == "random-forest" => {
                    check_observations(&record, case)
                }
                _ => panic!("missing {name} details"),
            }
        }
    }
    Ok(())
}
