//! Compare deterministic integer and conic decisions with the public DesignOptPy solvers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::branch_and_bound::{BranchAndBoundOptions, Cuts, branch_and_bound};
use designopt_point::conic_interior_point::{ConicInteriorPointOptions, solve_conic_program};
use designopt_point::conic_program::{ConicProgram, PositiveSemidefiniteCone, SecondOrderCone};
use designopt_point::constrained::ConstrainedCallbacks;
use designopt_point::intervals::{Interval, hessian_eigenvalue_bounds};
use designopt_point::nonlinear_branch_and_bound::{
    NonlinearBranchAndBoundOptions, nonlinear_branch_and_bound_with_callbacks,
};
use designopt_point::outer_approximation::{
    OuterApproximationOptions, outer_approximation_with_callbacks,
};
use designopt_point::programming::{
    LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program,
};
use designopt_point::spatial_branch_and_bound::{
    SpatialBranchAndBoundOptions, spatial_branch_and_bound_with_callbacks,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

#[derive(serde::Deserialize)]
struct Reference {
    cases: Vec<Value>,
}

fn cases(text: &str) -> Vec<Value> {
    serde_json::from_str::<Reference>(text).unwrap().cases
}

#[track_caller]
fn close(actual: f64, expected: &Value, tolerance: f64) {
    let target = expected.as_f64().unwrap();
    assert!(
        (actual - target).abs() <= tolerance,
        "{actual} differs from {target} by more than {tolerance}"
    );
}

#[track_caller]
fn evidence(actual: Option<f64>, expected: &Value, tolerance: f64) {
    if let Some(value) = actual {
        close(value, expected, tolerance);
    } else {
        assert_eq!(expected["state"], "unavailable");
    }
}

#[track_caller]
fn outcome(
    case: &Value,
    status: OptimizationStatus,
    success: bool,
    iterations: usize,
    point: &Array1<f64>,
    cost: f64,
    tolerance: f64,
) {
    assert_eq!(status.as_str(), case["status"]);
    assert_eq!(success, case["success"]);
    assert_eq!(iterations, case["n_iterations"]);
    let expected = case["point"].as_array().unwrap();
    assert_eq!(point.len(), expected.len());
    for (&coordinate, target) in point.iter().zip(expected) {
        close(coordinate, target, tolerance);
    }
    close(cost, &case["objective_value"], tolerance);
}

#[track_caller]
fn search_bounds(
    case: &Value,
    subproblems: usize,
    lower: Option<f64>,
    gap: Option<f64>,
    tolerance: f64,
) {
    assert_eq!(subproblems, case["subproblems"]);
    evidence(lower, &case["lower_bound"], tolerance);
    evidence(gap, &case["absolute_gap"], tolerance);
}

/// Symmetric packing scales the off-diagonal entry and preserves its sign.
#[test]
fn symmetric_coordinates_match_designoptpy() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/G136-symmetric-packing.json"
    )) {
        let cone = PositiveSemidefiniteCone::new(2)?;
        let matrix = Array2::from_shape_fn((2, 2), |(i, j)| case["matrix"][i][j].as_f64().unwrap());
        let packed = cone.pack(matrix.view())?;
        let unpacked = cone.unpack(packed.view())?;
        for (i, &entry) in packed.iter().enumerate() {
            close(entry, &case["packed"][i], 1e-15);
        }
        for ((i, j), &entry) in unpacked.indexed_iter() {
            close(entry, &case["unpacked"][i][j], 1e-15);
        }
    }
    Ok(())
}

/// The revised allocation needs one dual pivot to recover primal feasibility.
#[test]
fn warm_start_matches_designoptpy() -> Result<()> {
    let bounds = ProgramBounds::new(array![0., 0.], array![3., 6.])?;
    let mut model = LinearProgram::new(array![-2., -1.], bounds)?;
    model.constant = 1.;
    model.constraints.equality_matrix = array![[1., 1.]];
    model.constraints.equality_rhs = array![4.];
    let parent = solve_linear_program(&model, &SimplexOptions::default())?;
    let basis = parent.basis.unwrap();
    model.bounds.lower[1] = 2.;
    for case in cases(include_str!(
        "data/reference-vectors/G138-dual-simplex.json"
    )) {
        assert_eq!(
            serde_json::to_value(&basis.at_upper).unwrap(),
            case["at_upper"]
        );
        let options = SimplexOptions {
            warm_start: Some(basis.clone()),
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let result = solve_linear_program(&model, &options)?;
        outcome(
            &case,
            result.status,
            result.success,
            result.n_iterations,
            &result.point,
            result.objective_value.unwrap(),
            0.,
        );
        assert_eq!(result.feasible, case["feasible"].as_bool());
        evidence(
            result.evidence.dual_lower_bound,
            &case["dual_lower_bound"],
            0.,
        );
    }
    Ok(())
}

/// An estimated entry clears the guarantee even when the numeric limits stay the same.
#[test]
fn interval_curvature_matches_designoptpy() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/G139-interval-curvature.json"
    )) {
        let x = Interval::with_rigor(-1.3, 0.1, case["input_rigorous"].as_bool().unwrap())?;
        let y = Interval::new(-3.7, -0.3)?;
        let z = x * y;
        assert_eq!(z.lower(), case["product"][0]);
        assert_eq!(z.upper(), case["product"][1]);
        let bounds = hessian_eigenvalue_bounds(array![[y, z], [z, x]].view(), None)?;
        assert_eq!(bounds.lower, case["lower"]);
        assert_eq!(bounds.upper, case["upper"]);
        assert_eq!(bounds.bound_rigorous, case["bound_rigorous"]);
    }
    Ok(())
}

/// Variable selection, node limits and cuts give different bounds on the same square.
#[test]
fn integer_linear_search_matches_designoptpy() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/G140-integer-linear.json"
    )) {
        let bounds = ProgramBounds::new(array![0., 0.], array![1., 1.])?;
        let mut model = LinearProgram::new(array![-3., -2.], bounds)?;
        model.constraints.inequality_matrix = array![[2., 2.]];
        model.constraints.inequality_rhs = array![3.];
        model.integer_variables =
            serde_json::from_value(case["integer_variables"].clone()).unwrap();
        let options = BranchAndBoundOptions {
            cuts: Cuts::from_name(case["cuts"].as_str().unwrap()).unwrap(),
            max_nodes: case["max_nodes"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let result = branch_and_bound(&model, &options)?;
        outcome(
            &case,
            result.status,
            result.success,
            result.n_iterations,
            &result.point,
            result.objective_value.unwrap(),
            0.,
        );
        search_bounds(
            &case,
            result.counts.subproblems,
            result.lower_bound,
            result.absolute_gap,
            0.,
        );
        assert_eq!(result.global_cuts, case["global_cuts"]);
        assert_eq!(result.local_cuts, case["local_cuts"]);
    }
    Ok(())
}

/// Convexity controls whether a local integer minimum has a global bound.
#[test]
fn nonlinear_tree_matches_designoptpy() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/G142-nonlinear-branching.json"
    )) {
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.25).powi(2));
        let bounds = PointBounds::new(array![0.], array![3.])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
        problem.integer_variables = vec![0];
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2. * (x[0] - 1.25)]);
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        };
        let options = NonlinearBranchAndBoundOptions {
            assume_convex: case["assume_convex"].as_bool().unwrap(),
            ..Default::default()
        };
        let result = nonlinear_branch_and_bound_with_callbacks(
            &mut problem,
            &options,
            &mut callbacks,
            None,
        )?;
        outcome(
            &case,
            result.status,
            result.success,
            result.n_iterations,
            &result.point,
            result.objective_value.unwrap(),
            1e-12,
        );
        search_bounds(
            &case,
            result.counts.subproblems,
            result.lower_bound,
            result.absolute_gap,
            1e-12,
        );
    }
    Ok(())
}

/// The master gap only certifies a global optimum with the convexity assumption.
#[test]
fn outer_approximation_matches_designoptpy() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/G143-outer-approximation.json"
    )) {
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.25).powi(2));
        let bounds = PointBounds::new(array![0.], array![3.])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
        problem.integer_variables = vec![0];
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2. * (x[0] - 1.25)]);
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        };
        let options = OuterApproximationOptions {
            assume_convex: case["assume_convex"].as_bool().unwrap(),
            ..Default::default()
        };
        let result =
            outer_approximation_with_callbacks(&mut problem, &options, &mut callbacks, None)?;
        outcome(
            &case,
            result.status,
            result.success,
            result.n_iterations,
            &result.point,
            result.objective_value.unwrap(),
            1e-12,
        );
        search_bounds(
            &case,
            result.counts.subproblems,
            result.lower_bound,
            result.absolute_gap,
            1e-12,
        );
    }
    Ok(())
}

/// Equal numeric curvature estimates do not carry the same proof as verified intervals.
#[test]
fn spatial_tree_matches_designoptpy() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/G144-spatial-branching.json"
    )) {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
        let bounds = PointBounds::new(array![-1.], array![1.])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![-2. * x[0]]);
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        };
        let curvature = Interval::with_rigor(-2., -2., case["input_rigorous"].as_bool().unwrap())?;
        let mut hessians = |_: &[Interval]| Ok(vec![array![[curvature]]]);
        let options = SpatialBranchAndBoundOptions {
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let result = spatial_branch_and_bound_with_callbacks(
            &mut problem,
            &options,
            &mut callbacks,
            Some(&mut hessians),
            None,
        )?;
        outcome(
            &case,
            result.status,
            result.success,
            result.n_iterations,
            &result.point,
            result.objective_value.unwrap(),
            1e-12,
        );
        search_bounds(
            &case,
            result.counts.subproblems,
            result.lower_bound,
            result.absolute_gap,
            1e-12,
        );
        assert_eq!(result.bound_rigorous, case["bound_rigorous"]);
    }
    Ok(())
}

/// The conic solver must separate an interrupted embedding from a checked minimum radius.
#[test]
fn conic_embedding_matches_designoptpy() -> Result<()> {
    let model = ConicProgram::new(
        array![1.],
        Array2::zeros((0, 1)),
        Array1::zeros(0),
        array![[-1.], [0.], [0.]],
        array![0., 3., 4.],
        vec![SecondOrderCone::new(3)?.into()],
    )?;
    for case in cases(include_str!(
        "data/reference-vectors/G145-conic-embedding.json"
    )) {
        let options = ConicInteriorPointOptions {
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let result = solve_conic_program(&model, &options)?;
        outcome(
            &case,
            result.status,
            result.success,
            result.n_iterations,
            &result.point,
            result.objective_value,
            1e-9,
        );
        assert_eq!(result.feasible, case["feasible"]);
        evidence(result.dual_lower_bound, &case["dual_lower_bound"], 1e-9);
        evidence(result.duality_gap, &case["duality_gap"], 1e-9);
    }
    Ok(())
}
