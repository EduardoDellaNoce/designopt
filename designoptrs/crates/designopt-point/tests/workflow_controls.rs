//! Named workflow evidence preserves optional counts and constrained callback applicability.

use designopt_point::EvaluationCounts;
use designopt_point::constrained::ConstrainedCallbacks;

/// Named output keeps physical rows, batches, derivative work, absent attempts, and zero attempts distinct.
#[test]
fn named_counts_preserve_measured_work_and_unavailable_analytic_providers() {
    let counts = EvaluationCounts {
        objective: 5,
        objective_batches: 2,
        gradient: 3,
        constraints: 7,
        constraint_batches: 4,
        hessian: 6,
        hessian_vector_products: 11,
        subproblems: 8,
        analytic_gradient: None,
        analytic_hessian: Some(0),
        analytic_constraint_jacobian: Some(9),
    };
    assert_eq!(
        counts.named_counts().collect::<Vec<_>>(),
        vec![
            ("objective", Some(5)),
            ("objective_batches", Some(2)),
            ("gradient", Some(3)),
            ("constraints", Some(7)),
            ("constraint_batches", Some(4)),
            ("hessian", Some(6)),
            ("hessian_vector_products", Some(11)),
            ("subproblems", Some(8)),
            ("analytic_gradient", None),
            ("analytic_hessian", Some(0)),
            ("analytic_constraint_jacobian", Some(9)),
            ("total", Some(12)),
        ]
    );
    let overflow = EvaluationCounts {
        objective: usize::MAX,
        constraints: 1,
        ..counts
    };
    assert_eq!(
        overflow.named_counts().last(),
        Some(("total", Some(usize::MAX)))
    );
}

/// Method-specific hooks remain separate from common derivatives, recovery, and unknown controls.
#[test]
fn constrained_controls_follow_the_selected_native_method() {
    for (method, control, supported) in [
        ("slp", "linear_solver", true),
        ("slp", "hessian", false),
        ("sqp", "line_search", true),
        ("sqp", "move_limits", false),
        ("penalty", "penalty_update", true),
        ("augmented-lagrangian", "penalty_update", false),
        ("feasible-start", "inner_optimizer", true),
        ("feasible-start", "gradient", false),
        ("mma", "mma_solver", true),
        ("mma", "jacobian", true),
        ("penalty", "hessian_model", false),
    ] {
        assert_eq!(
            ConstrainedCallbacks::supports_control(method, control),
            Some(supported)
        );
    }
    assert_eq!(
        ConstrainedCallbacks::supports_control("penalty", "unknown"),
        None
    );
}
