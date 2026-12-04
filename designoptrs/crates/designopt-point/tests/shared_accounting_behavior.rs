//! Protect shared callback-row admission, actual invocation counts, and final evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::accounting::{EvaluationBudget, EvaluationLedger};
use designopt_point::{
    ObservationWitness, OptimizationStatus, QualificationEvidence, observed_feasibility,
    qualify_result,
};
use ndarray::array;

/// A complete operation must fit both callback channels before its first invocation.
#[test]
fn initialization_denies_the_whole_batch_before_any_callback() {
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(3) });
    let denial = ledger.reserve(2, 2).expect_err("four rows cannot fit");
    assert_eq!(denial.counts.total(), 0);
    assert_eq!(ledger.counts().objective_batches, 0);
    assert_eq!(ledger.counts().constraint_batches, 0);
    assert_eq!(ledger.remaining(), Some(3));
    assert!(ledger.exhausted());
}

/// A failed callback consumes only its invoked rows, and unstarted reserved callbacks consume no work.
#[test]
fn failed_callback_counts_only_invoked_rows_and_releases_unstarted_rows() {
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(5) });
    let mut reservation = ledger.reserve(2, 2).expect("complete operation fits");
    reservation
        .begin_objective(1)
        .expect("one objective row held");
    let mut invocations = 0;
    let mut failing_callback = || -> Result<(), &'static str> {
        invocations += 1;
        Err("callback failed")
    };
    assert_eq!(failing_callback(), Err("callback failed"));
    drop(reservation);
    assert_eq!(invocations, 1);
    assert_eq!(ledger.counts().objective, 1);
    assert_eq!(ledger.counts().objective_batches, 1);
    assert_eq!(ledger.counts().constraints, 0);
    assert_eq!(ledger.remaining(), Some(4));
    assert!(!ledger.exhausted());
}

/// Nested probes share held capacity, and a caught denial cannot restore successful convergence.
#[test]
fn nested_denial_stays_visible_after_a_custom_callback_swallows_it() {
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(3) });
    let nested = ledger.clone();
    let mut reservation = ledger.reserve(1, 2).expect("three callback rows fit");
    reservation.begin_objective(1).expect("objective row held");
    assert!(nested.reserve(1, 0).is_err());
    reservation
        .begin_constraints(1)
        .expect("inequality callback row held");
    reservation
        .begin_constraints(1)
        .expect("equality callback row held");
    drop(reservation);
    let counts = ledger.counts();
    assert_eq!(counts.objective, 1);
    assert_eq!(counts.constraints, 2);
    assert_eq!(counts.objective_batches, 1);
    assert_eq!(counts.constraint_batches, 2);
    let qualification = qualify_result(
        OptimizationStatus::Converged,
        true,
        QualificationEvidence::Known(true),
        ledger.exhausted(),
    );
    assert_eq!(qualification.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(qualification.solver_status, OptimizationStatus::Converged);
    assert_eq!(qualification.feasible, Some(true));
    assert!(!qualification.success);
}

/// Exact exhaustion alone does not withdraw a completed accepted-observation certificate.
#[test]
fn exact_budget_use_preserves_success_with_complete_final_evidence() {
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(1) });
    let mut reservation = ledger.reserve(1, 0).expect("one objective row fits");
    reservation.begin_objective(1).expect("objective row held");
    drop(reservation);
    assert_eq!(ledger.remaining(), Some(0));
    let qualified = qualify_result(
        OptimizationStatus::Converged,
        true,
        QualificationEvidence::Known(true),
        ledger.exhausted(),
    );
    assert_eq!(qualified.status, OptimizationStatus::Converged);
    assert!(qualified.success);
    let denied_final_check = qualify_result(
        OptimizationStatus::Converged,
        true,
        QualificationEvidence::BudgetDenied,
        false,
    );
    assert_eq!(
        denied_final_check.status,
        OptimizationStatus::MaxEvaluations
    );
    assert_eq!(
        denied_final_check.solver_status,
        OptimizationStatus::Converged
    );
    assert_eq!(denied_final_check.feasible, None);
    assert!(!denied_final_check.success);
}

/// A completed physical infeasibility verdict replaces both nominal convergence statuses.
#[test]
fn completed_infeasible_qualification_updates_public_and_solver_status() {
    for nominal in [OptimizationStatus::Converged, OptimizationStatus::Optimal] {
        let qualified = qualify_result(nominal, true, QualificationEvidence::Known(false), false);
        assert_eq!(qualified.status, OptimizationStatus::Infeasible);
        assert_eq!(qualified.solver_status, OptimizationStatus::Infeasible);
        assert_eq!(qualified.feasible, Some(false));
        assert!(!qualified.success);

        let denied = qualify_result(nominal, true, QualificationEvidence::Known(false), true);
        assert_eq!(denied.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(denied.solver_status, nominal);
        assert_eq!(denied.feasible, Some(false));

        let unavailable = qualify_result(nominal, true, QualificationEvidence::BudgetDenied, false);
        assert_eq!(unavailable.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(unavailable.solver_status, nominal);
        assert_eq!(unavailable.feasible, None);
    }
    for rejection in [
        OptimizationStatus::RejectedDesign,
        OptimizationStatus::FinalFeasibilityFailed,
    ] {
        let qualified =
            qualify_result(rejection, false, QualificationEvidence::Known(false), false);
        assert_eq!(qualified.status, rejection);
        assert_eq!(qualified.solver_status, rejection);
    }
}

/// Non-finite objectives retain constraint evidence, while conflicting duplicate observations do not certify it.
#[test]
fn accepted_witness_preserves_stateful_observation_identity() {
    let point = array![0.5];
    let accepted = ObservationWitness::new(point.clone(), Some(f64::INFINITY), true, Some(0.0))
        .expect("constraint evidence is independent of objective finiteness");
    let later = ObservationWitness::new(point.clone(), Some(2.0), false, Some(1.0))
        .expect("later observation at the same coordinates is distinct");
    assert!(accepted.matches(point.view(), Some(f64::INFINITY)));
    assert!(!accepted.matches(point.view(), Some(2.0)));
    assert_eq!(
        observed_feasibility(point.view(), std::slice::from_ref(&accepted)),
        Some(true)
    );
    assert_eq!(
        observed_feasibility(point.view(), &[accepted.clone(), later]),
        None
    );
    assert!(accepted.feasible);
    assert_eq!(observed_feasibility(array![0.25].view(), &[accepted]), None);
}
