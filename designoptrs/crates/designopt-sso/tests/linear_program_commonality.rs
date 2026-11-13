//! The linear-program test decides planar commonality: a Chebyshev-center witness or a checked Farkas certificate.
//!
//! The fixtures disable the score search, so the linear program alone decides. They protect against
//! thin overlaps that stay unresolved, disjoint regions with overlapping boxes that stay unresolved,
//! and false decisions from extreme coefficients or from region classes without linear membership.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::{CandidateRegion, CornerCut, CornerRemovalRegion, PlanarCut, PlanarRegion};
use designopt_sso::family::*;
use ndarray::{Array1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the unit square.
fn square() -> DesignBox {
    DesignBox::new(Array1::zeros(2), Array1::ones(2)).unwrap()
}

/// Return the planar region of the unit square that keeps `normal · (x - anchor) >= 0`.
fn half_plane(anchor: [f64; 2], normal: [f64; 2]) -> PlanarRegion {
    let cut = PlanarCut::new(
        Array1::from_vec(anchor.to_vec()),
        Array1::from_vec(normal.to_vec()),
        Array1::ones(2),
    )
    .unwrap();
    PlanarRegion::new(square(), vec![cut]).unwrap()
}

/// Return options in which only the linear program can decide.
fn linear_program_only() -> CommonDesignOptions {
    CommonDesignOptions {
        check_score_optimization: false,
        ..CommonDesignOptions::default()
    }
}

/// A strip of width 5e-4 holds no retained sample; the Chebyshev center is a verified witness.
/// It protects against a thin common region reported as a search miss.
#[test]
fn thin_common_region_is_found_feasible() {
    let right = half_plane([0.5, 0.5], [1.0, 0.0]);
    let left = half_plane([0.5005, 0.5], [-1.0, 0.0]);
    let regions: [&dyn CandidateRegion; 2] = [&right, &left];
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let found = find_common_design(&regions, &linear_program_only(), &mut rng, None, None).unwrap();
    assert_eq!(found.outcome, SearchOutcome::Feasible);
    assert_eq!(found.reason, CommonDesignReason::LinearProgramWitness);
    let design = found.design.unwrap();
    assert!(design[0] > 0.5 && design[0] < 0.5005);
    let evidence = found.linear_program.unwrap();
    assert_eq!(evidence.outcome, PolyhedralOutcome::Interior);
    assert!(evidence.largest_normalized_residual.unwrap() < 0.0);
    assert_eq!(found.diagnostics.linear_program_tests, 1);
    let without = find_common_design(
        &regions,
        &CommonDesignOptions {
            check_with_linear_program: false,
            ..linear_program_only()
        },
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_eq!(without.outcome, SearchOutcome::SearchMiss);
    assert!(without.linear_program.is_none());
}

/// Disjoint half-planes are certified empty; half-planes that share one line are not.
/// A constant caller row that no point meets is certified empty with a negative residual.
/// It protects against an emptiness proof that excludes a shared boundary point, and against
/// a certificate residual with the wrong sign.
#[test]
fn only_disjoint_regions_are_certified_failed() {
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let right = half_plane([0.6, 0.5], [1.0, 0.0]);
    let left = half_plane([0.4, 0.5], [-1.0, 0.0]);
    let disjoint = find_common_design(
        &[&right, &left],
        &linear_program_only(),
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_eq!(disjoint.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(
        disjoint.reason,
        CommonDesignReason::CertifiedEmptyLinearProgram
    );
    assert!(disjoint.design.is_none());
    assert!(
        disjoint
            .linear_program
            .unwrap()
            .certificate_residual
            .unwrap()
            < 0.0
    );
    // The shared line x = 0.5 has zero area but accepted points, so no certificate may hold.
    let touching_right = half_plane([0.5, 0.5], [1.0, 0.0]);
    let touching_left = half_plane([0.5, 0.5], [-1.0, 0.0]);
    let touching = find_common_design(
        &[&touching_right, &touching_left],
        &linear_program_only(),
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_ne!(touching.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(
        touching.linear_program.unwrap().outcome,
        PolyhedralOutcome::Undecided
    );
    // The constant row 0 * x <= -1 holds for no point of the square.
    let constant_rows = LinearInequalities {
        matrix: array![[0.0, 0.0]],
        rhs: array![-1.0],
    };
    let regions: [&dyn CandidateRegion; 1] = [&right];
    let constant = polyhedral_intersection(&regions, &square(), Some(&constant_rows), 0.0).unwrap();
    assert_eq!(constant.outcome, PolyhedralOutcome::Empty);
    assert!(constant.certificate_residual.unwrap() < 0.0);
}

/// Caller rows with extreme coefficients give a correct decision or none, never a false one.
/// It protects against a false witness or a false emptiness proof from badly scaled rows.
#[test]
fn extreme_row_coefficients_give_no_false_decision() {
    let region = half_plane([0.25, 0.5], [1.0, 0.0]);
    let regions: [&dyn CandidateRegion; 1] = [&region];
    // x1 <= 0.5, written with a coefficient near the top of the floating-point range: feasible.
    let feasible_rows = LinearInequalities {
        matrix: array![[1e300, 0.0]],
        rhs: array![0.5e300],
    };
    let feasible =
        polyhedral_intersection(&regions, &square(), Some(&feasible_rows), 1e-6).unwrap();
    assert_ne!(feasible.outcome, PolyhedralOutcome::Empty);
    if let Some(point) = feasible.point {
        assert!(point[0] >= 0.25 && point[0] <= 0.5);
    }
    // x1 <= -1, written with tiny coefficients: no point of the square satisfies it.
    let empty_rows = LinearInequalities {
        matrix: array![[1e-300, 0.0]],
        rhs: array![-1e-300],
    };
    let empty = polyhedral_intersection(&regions, &square(), Some(&empty_rows), 0.0).unwrap();
    assert_ne!(empty.outcome, PolyhedralOutcome::Interior);
    assert!(empty.point.is_none());
}

/// A corner region has no linear membership description, so the test does not apply and proves nothing.
/// It protects against an emptiness proof for a region that the rows do not describe.
#[test]
fn region_without_linear_membership_gives_no_emptiness_proof() {
    let planar = half_plane([0.6, 0.5], [1.0, 0.0]);
    let corner = CornerRemovalRegion::new(
        square(),
        vec![CornerCut::new(array![0.4, 0.0], array![true, false]).unwrap()],
    )
    .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let result = find_common_design(
        &[&planar, &corner],
        &linear_program_only(),
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_ne!(result.outcome, SearchOutcome::CertifiedInfeasible);
    let evidence = result.linear_program.unwrap();
    assert_eq!(evidence.outcome, PolyhedralOutcome::NotApplicable);
    assert!(!evidence.is_applicable);
}
