//! Protect independent UAV seed qualification, the thrust bridge, and the genuine phase I repair.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_examples::uav_seed_search::{
    SeedRepair, SeedRepairOptions, UavSeedEvaluation, UavSeedEvaluator, UavSeedRepair,
    UavSeedSearchOptions, UavSeedStarts, bridged_deficits, repair_seed, uav_seed_search,
};
use designopt_point::line_search::{BacktrackingOptions, LineSearchOptions};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

/// Return requirements x0<=0.5 and x1<=0.5 with thrust/weight two and an inactive middle margin.
fn half_square(samples: ArrayView2<'_, f64>) -> Result<UavSeedEvaluation> {
    let performance = Array2::from_shape_fn((samples.nrows(), 3), |(row, column)| match column {
        0 => samples[[row, 0]] - 0.5,
        1 => -1.0,
        _ => samples[[row, 1]] - 0.5,
    });
    Ok(UavSeedEvaluation {
        evaluation: DesignEvaluation::new(
            performance,
            Array2::from_elem((samples.nrows(), 1), -1.0),
        )?,
        thrust_to_weight: Array1::from_elem(samples.nrows(), 2.0),
    })
}

/// A callback marker proves qualified starts bypass all repair work.
struct UnusableRepair;

impl UavSeedRepair for UnusableRepair {
    /// Fail if invoked. The qualified-start fixture must finish without this callback.
    fn repair(
        &mut self,
        _evaluator: &mut dyn UavSeedEvaluator,
        _start: ArrayView1<'_, f64>,
        _bounds: &DesignBox,
    ) -> Result<SeedRepair> {
        Err(DesignOptError::Evaluation(
            "qualified start was incorrectly repaired".into(),
        ))
    }
}

/// Return a chosen candidate and a misleading negative objective to exercise independent qualification.
struct CandidateRepair(Array1<f64>);

impl UavSeedRepair for CandidateRepair {
    /// Return the stored candidate without any model calls or native solver evidence.
    fn repair(
        &mut self,
        _evaluator: &mut dyn UavSeedEvaluator,
        _start: ArrayView1<'_, f64>,
        _bounds: &DesignBox,
    ) -> Result<SeedRepair> {
        Ok(SeedRepair {
            design: self.0.clone(),
            largest_deficit: -100.0,
            solver_result: None,
            model_evaluations: 0,
        })
    }
}

/// A positive speed deficit below hover gains the thrust shortfall; satisfied and above-hover rows keep their deficits.
#[test]
fn thrust_bridge_preserves_qualification_signs_and_original_residuals() {
    let input = UavSeedEvaluation {
        evaluation: DesignEvaluation::new(
            array![
                [0.0, f64::NEG_INFINITY, 0.3],
                [0.0, f64::NEG_INFINITY, -0.2],
                [0.0, f64::NEG_INFINITY, 0.3]
            ],
            array![[f64::INFINITY], [-1.0], [-2.0]],
        )
        .unwrap(),
        thrust_to_weight: array![0.5, 0.5, 1.2],
    };
    let result = bridged_deficits(&input).unwrap();
    let expected = array![
        [0.0, -1.0, 0.8, 1.0],
        [0.0, -1.0, -0.2, -1.0],
        [0.0, -1.0, 0.3, -2.0]
    ];
    assert!(
        result
            .iter()
            .zip(expected.iter())
            .all(|(actual, expected)| (*actual - *expected).abs() < 1e-14)
    );
    assert_eq!(input.evaluation.performance_deficit()[[0, 2]], 0.3);
}

/// Accept qualified starts without repair and reject invalid repaired candidates despite their negative solver objective.
#[test]
fn seed_acceptance_depends_on_raw_deficits_and_bounds() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let options = UavSeedSearchOptions::new(1, 1).unwrap();
    let result = uav_seed_search(
        &mut half_square,
        &bounds,
        UavSeedStarts::Samples(array![[0.2, 0.1]].view()),
        &options,
        Some(&mut UnusableRepair),
    )
    .unwrap();
    assert!(result.complete);
    assert_eq!(result.attempts, 1);
    assert!(result.repairs[0].is_none());
    assert_eq!(result.qualification_evaluations, 1);
    assert_eq!(result.best_candidate.unwrap(), array![0.2, 0.1]);
    for invalid in [array![0.9, 0.9], array![-0.1, 0.1], array![0.1]] {
        let result = uav_seed_search(
            &mut half_square,
            &bounds,
            UavSeedStarts::Samples(array![[0.8, 0.9]].view()),
            &options,
            Some(&mut CandidateRepair(invalid)),
        )
        .unwrap();
        assert!(!result.complete);
        assert_eq!(result.accepted, 0);
        assert_eq!(result.seeds.dim(), (0, 2));
        assert_eq!(result.remaining, 1);
    }
    assert!(UavSeedSearchOptions::new(1, 0).is_err());
}

/// Native phase I uses unbounded slack and returns a candidate that passes a fresh raw check.
#[test]
fn default_phase_one_repair_qualifies_a_failed_half_square_start() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let result = uav_seed_search(
        &mut half_square,
        &bounds,
        UavSeedStarts::Samples(array![[0.8, 0.9]].view()),
        &UavSeedSearchOptions::new(1, 1).unwrap(),
        None,
    )
    .unwrap();
    let repair = result.repairs.first().and_then(Option::as_ref);
    let solver = repair.and_then(|record| record.solver_result.as_ref());
    let subproblem = solver.and_then(|record| record.subproblem_failure.as_ref());
    assert!(
        result.complete,
        "phase I qualification failed: raw_start={:?}; raw_final={:?}; repaired_design={:?}; slack={:?}; solver_status={:?}; solver_point={:?}; solver_constraints={:?}; solver_iterations={:?}; solver_message={:?}; qp_status={:?}; qp_point={:?}; qp_evidence={:?}; qp_iterations={:?}; qp_multipliers_inequality_lower_upper={:?}; qp_history_tail={:?}; curvature_shift={:?}",
        result.initial_residuals,
        result.residuals,
        repair.map(|record| &record.design),
        repair.map(|record| record.largest_deficit),
        solver.map(|record| &record.status),
        solver.map(|record| &record.point),
        solver.map(|record| &record.final_constraints),
        solver.map(|record| record.n_iterations),
        solver.map(|record| &record.message),
        subproblem.map(|record| &record.status),
        subproblem.map(|record| &record.point),
        subproblem.map(|record| &record.evidence),
        subproblem.map(|record| record.n_iterations),
        subproblem.map(|record| (
            &record.inequality_multipliers,
            &record.lower_bound_multipliers,
            &record.upper_bound_multipliers
        )),
        subproblem.map(|record| record.history.iter().rev().take(4).collect::<Vec<_>>()),
        solver.map(|record| record.maximum_curvature_shift),
    );
    assert!(
        result.initial_residuals[0]
            .as_ref()
            .unwrap()
            .iter()
            .any(|value| *value > 0.0)
    );
    assert!(
        result.residuals[0]
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| *value <= 0.0)
    );
    let repair = result.repairs[0].as_ref().unwrap();
    assert!(repair.model_evaluations > 0);
    assert!(repair.solver_result.as_ref().unwrap().n_iterations <= 60);
    assert_eq!(result.qualification_evaluations, 2);
}

/// The repair rejects solver line-search options that its own Armijo search would ignore.
#[test]
fn repair_rejects_a_changed_solver_line_search() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let mut options = SeedRepairOptions::default();
    options.solver.line_search_options = LineSearchOptions::Armijo(BacktrackingOptions::default());
    let error =
        repair_seed(&mut half_square, array![0.8, 0.9].view(), &bounds, &options).unwrap_err();
    assert!(error.to_string().contains("line_search_options"), "{error}");
}
