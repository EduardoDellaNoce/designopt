//! Protect genuine bound-only default family solves without fabricated nonlinear rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_sso::family::*;
use ndarray::array;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// The default route must actually refine a nonoptimal start when no physical residual exists.
#[test]
fn default_bound_only_family_refines_cost_and_preserves_empty_raw_channels() -> Result<()> {
    let calls = Cell::new(0_usize);
    let result = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &[DesignBox::new(array![0.0], array![1.0])?],
            coordinates: &[0],
        },
        None,
        &FamilyOptimizationOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(41),
        |point, _| {
            calls.set(calls.get() + 1);
            Ok((point[0] - 0.2).powi(2))
        },
        None,
        None,
    )?;
    let best = result
        .best
        .expect("the bounded quadratic has a feasible minimum");
    assert!((best.design.as_ref().expect("verified design")[0] - 0.2).abs() < 1e-5);
    assert!(best.cost.expect("recomputed finite cost") < 1e-10);
    assert_eq!(result.diagnostics.objective_evaluations, calls.get());
    assert_eq!(result.diagnostics.constraint_evaluations, 0);
    let check = best
        .evidence
        .candidate
        .expect("independently checked final proposal");
    assert_eq!(check.inequality, Some(Vec::new()));
    assert_eq!(check.equality, Some(Vec::new()));
    assert!(best.continuous.expect("default local solve").iterations > 0);
    Ok(())
}

/// The existing SQP bound quadratic program must retain off-diagonal coupling at an active bound.
#[test]
fn bound_only_family_keeps_coupled_quadratic_quality_at_an_active_face() -> Result<()> {
    let result = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &[DesignBox::new(array![0.0, 0.0], array![1.0, 0.6])?],
            coordinates: &[0, 1],
        },
        None,
        &FamilyOptimizationOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(42),
        |point, _| {
            let x = point[0] - 0.2;
            let y = point[1] - 0.8;
            Ok(x * x + 2.0 * x * y + 2.0 * y * y)
        },
        None,
        None,
    )?;
    let best = result
        .best
        .expect("the box-constrained quadratic has a unique minimum");
    let design = best.design.expect("verified design");
    assert!((design[0] - 0.4).abs() < 1e-5);
    assert!((design[1] - 0.6).abs() < 1e-5);
    assert!((best.cost.expect("recomputed cost") - 0.04).abs() < 1e-8);
    Ok(())
}

/// Positive infinity remains an unavailable cost, rather than a new local finite-value exception.
#[test]
fn bound_only_family_preserves_positive_infinite_cost_rejection() -> Result<()> {
    let result = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &[DesignBox::new(array![0.0], array![1.0])?],
            coordinates: &[0],
        },
        None,
        &FamilyOptimizationOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(43),
        |_, _| Ok(f64::INFINITY),
        None,
        None,
    )?;
    assert!(result.best.is_none());
    let candidate = &result.candidates.expect("retained assignment evidence")[0];
    assert_eq!(candidate.outcome, SearchOutcome::SearchMiss);
    assert_eq!(candidate.evidence.source, CheckSource::None);
    assert_eq!(
        candidate
            .evidence
            .incumbent
            .as_ref()
            .expect("checked start")
            .rejection_reason,
        Some(RejectionReason::InvalidCost)
    );
    assert_eq!(
        candidate
            .evidence
            .candidate
            .as_ref()
            .expect("checked proposal")
            .rejection_reason,
        Some(RejectionReason::InvalidCost)
    );
    Ok(())
}
