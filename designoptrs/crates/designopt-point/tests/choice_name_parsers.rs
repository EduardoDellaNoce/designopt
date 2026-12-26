//! Protects the choice-name rule of the point solver names.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::workflow::PointSolver;

/// A solver name in another letter case or with `_` selects the solver of the canonical name.
#[test]
fn solver_names_select_the_canonical_solver() {
    let solver = PointSolver::from_name("Nelder_Mead").expect("Nelder_Mead names nelder-mead");
    assert_eq!(solver.as_str(), "nelder-mead");
    assert_eq!(
        PointSolver::from_name("QUASI-NEWTON").map(|solver| solver.as_str()),
        Some("quasi-newton")
    );
    for name in ["stogo", "esch"] {
        assert_eq!(PointSolver::from_name(name).unwrap().as_str(), name);
    }
    assert!(PointSolver::from_name("nelder mead").is_none());
}
