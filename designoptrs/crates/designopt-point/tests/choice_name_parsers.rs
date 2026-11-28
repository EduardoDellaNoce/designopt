//! Protects the choice-name rule of the point solver names.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_point::workflow::PointSolver;

/// A solver name in another letter case or with `_` selects the solver of the canonical name.
///
/// Fixture: `Nelder_Mead` and `QUASI-NEWTON` have the choice keys of `nelder-mead` and
/// `quasi-newton`; `nelder mead` keeps its space and names no solver.
///
/// Regression: `PointSolver::from_name` compared exactly, so the solver names of DesignOptPy `solve`
/// in another spelling failed in DesignOptRs.
#[test]
fn solver_names_select_the_canonical_solver() {
    let solver = PointSolver::from_name("Nelder_Mead").expect("Nelder_Mead names nelder-mead");
    assert_eq!(solver.as_str(), "nelder-mead");
    assert_eq!(
        PointSolver::from_name("QUASI-NEWTON").map(|solver| solver.as_str()),
        Some("quasi-newton")
    );
    assert!(PointSolver::from_name("nelder mead").is_none());
}
