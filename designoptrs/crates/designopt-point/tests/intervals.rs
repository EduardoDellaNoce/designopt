//! Check outward arithmetic, Hessian evidence and finite-difference sampling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::intervals::{Interval, estimate_hessian_bounds, hessian_eigenvalue_bounds};
use ndarray::{Array2, array};
use num_rational::BigRational;

/// Keep every exact corner result even when a rounded endpoint moves inward.
#[test]
fn interval_arithmetic_encloses_exact_corner_values() -> Result<()> {
    let x = Interval::new(-1.3, 0.1)?;
    let y = Interval::new(-3.7, -0.3)?;
    let rational = |v| BigRational::from_float(v).expect("finite input or endpoint");
    for a in [x.lower(), x.upper()] {
        for b in [y.lower(), y.upper()] {
            let (p, q) = (rational(a), rational(b));
            for (bound, exact) in [
                (x + y, &p + &q),
                (x - y, &p - &q),
                (x * y, &p * &q),
                (x / y, &p / &q),
            ] {
                assert!(bound.bound_rigorous());
                assert!(rational(bound.lower()) <= exact && exact <= rational(bound.upper()));
            }
        }
    }
    Ok(())
}

/// Enclose a tiny result that rounds to zero and discard any overflowing range.
#[test]
fn subnormal_results_and_overflows_have_distinct_evidence() -> Result<()> {
    let tiny = f64::from_bits(1);
    let small = Interval::new(tiny, tiny)?;
    for result in [tiny * Interval::new(0.5, 0.5)?, small / 2.] {
        assert!(result.bound_rigorous() && result.lower() <= 0. && result.upper() >= tiny);
    }
    let huge = Interval::new(1., f64::MAX)?;
    for lost in [huge * 2., huge + huge, 1. / small, huge.exp()] {
        assert_eq!(
            (lost.lower(), lost.upper()),
            (f64::NEG_INFINITY, f64::INFINITY)
        );
        assert!(!lost.bound_rigorous());
    }
    assert!(Interval::new(f64::NAN, 1.).is_err());
    assert!(Interval::new(2., 1.).is_err());
    assert!(!Interval::new(0., f64::INFINITY)?.bound_rigorous());
    Ok(())
}

/// Integral exponents retain evidence through repeated squaring and reciprocals.
#[test]
fn powers_keep_integer_exponents_exact() -> Result<()> {
    let x = Interval::new(-2., 1.)?;
    let even = x.powi(6);
    assert!(even.bound_rigorous() && even.lower() == 0. && even.upper() >= 64.);
    assert!(x.powf(3.)?.lower() <= -8. && x.powi(3).upper() >= 1.);
    let y = Interval::new(1., 2.)?.powi(-2);
    assert!(y.bound_rigorous() && y.lower() <= 0.25 && y.upper() >= 1.);
    let unit = Interval::new(-1., -1.)?;
    let power = unit.powf(4_294_967_297.)?;
    assert!(power.bound_rigorous() && power.lower() <= -1. && power.upper() < 0.);
    let reciprocal = unit.powi(i32::MIN);
    assert!(reciprocal.bound_rigorous() && reciprocal.lower() <= 1. && reciprocal.upper() >= 1.);
    assert!(x.powf(f64::INFINITY).is_err());
    Ok(())
}

/// Library estimates must never restore a guarantee, even at a constant output.
#[test]
fn estimates_and_domain_errors_clear_the_guarantee() -> Result<()> {
    let x = Interval::new(-2., 1.)?;
    let y = Interval::new(1., 2.)?;
    for estimate in [y.powf(0.5)?, y.exp(), y.log(), y.sin(), y.cos(), x.tan()] {
        assert!(!(1. - 2. * estimate).bound_rigorous());
        assert!(!estimate.powi(0).bound_rigorous());
    }
    assert_eq!(Interval::new(0., std::f64::consts::TAU)?.sin().lower(), -1.);
    assert_eq!(Interval::new(-0.2, 0.2)?.cos().upper(), 1.);
    assert!((Interval::new(0., 0.25)?.tan().upper() - 0.25_f64.tan()).abs() < 1e-14);
    for lost in [1. / x, x.log(), x.powi(-1), x.powf(0.5)?, y.tan()] {
        assert!(!lost.bound_rigorous() && lost.upper() == f64::INFINITY);
    }
    Ok(())
}

/// An off-diagonal entry below one rounding step still widens the limits.
#[test]
fn gershgorin_limits_include_symmetric_extremes() -> Result<()> {
    let d = Interval::new(1., 1.)?;
    let r = Interval::new(-1e-18, 1e-18)?;
    let limits = hessian_eigenvalue_bounds(array![[d, r], [r, d]].view(), Some(2))?;
    assert!(limits.bound_rigorous && limits.lower < 1. && limits.upper > 1.);
    let e = Interval::with_rigor(0., 2., false)?;
    let estimate = hessian_eigenvalue_bounds(array![[d, e], [d, d]].view(), None)?;
    assert!(!estimate.bound_rigorous);
    assert!(estimate.lower.abs() < 1e-15 && (estimate.upper - 2.).abs() < 1e-15);
    let huge = Interval::new(1e308, 1e308)?;
    let lost = hessian_eigenvalue_bounds(Array2::from_elem((2, 2), huge).view(), None)?;
    assert!(!lost.bound_rigorous && lost.lower == f64::NEG_INFINITY && lost.upper == f64::INFINITY);
    assert!(hessian_eigenvalue_bounds(array![[d]].view(), Some(2)).is_err());
    assert!(hessian_eigenvalue_bounds(array![[d, r], [d, d]].view(), None).is_err());
    Ok(())
}

/// The same bounded probes estimate each output while isolating a failed column.
#[test]
fn estimated_bounds_share_rows_and_never_certify() -> Result<()> {
    let lower = array![-1., -2., 5.];
    let upper = array![1., 2., 5.];
    let mut batches = 0;
    let bounds = estimate_hessian_bounds(
        |points| {
            batches += 1;
            assert_eq!(points.dim(), (9, 3));
            let mut rows = Array2::zeros((points.nrows(), 3));
            for (i, row) in points.outer_iter().enumerate() {
                assert!((0..3).all(|j| lower[j] <= row[j] && row[j] <= upper[j]));
                let (x, y) = (row[0], row[1]);
                rows[(i, 0)] = x * x + 3. * x * y + y * y;
                rows[(i, 1)] = row[2];
                rows[(i, 2)] = f64::NAN;
            }
            Ok(rows)
        },
        lower.view(),
        upper.view(),
    )?;
    assert_eq!(batches, 1);
    assert_eq!(bounds.len(), 3);
    assert!(bounds.iter().all(|bound| !bound.bound_rigorous));
    assert!((bounds[0].lower + 1.).abs() < 1e-12 && (bounds[0].upper - 5.).abs() < 1e-12);
    assert_eq!((bounds[1].lower, bounds[1].upper), (0., 0.));
    assert_eq!(
        (bounds[2].lower, bounds[2].upper),
        (f64::NEG_INFINITY, f64::INFINITY)
    );
    Ok(())
}

/// A denied batch propagates unchanged. A tiny box cannot justify probes outside its bounds.
#[test]
fn estimation_respects_callback_errors_and_degenerate_boxes() -> Result<()> {
    let denied = estimate_hessian_bounds(
        |points| {
            assert_eq!(points.nrows(), 3);
            Err(DesignOptError::Evaluation("denied".into()))
        },
        array![-1.].view(),
        array![1.].view(),
    );
    assert!(matches!(denied, Err(DesignOptError::Evaluation(message)) if message == "denied"));
    let tiny = estimate_hessian_bounds(
        |_| panic!("no representable stencil"),
        array![1.].view(),
        array![1_f64.next_up()].view(),
    );
    assert!(matches!(tiny, Err(DesignOptError::Numerical(_))));
    let fixed = estimate_hessian_bounds(
        |points| Ok(points.to_owned()),
        array![1.].view(),
        array![1.].view(),
    )?;
    assert!(!fixed[0].bound_rigorous && fixed[0].lower == 0. && fixed[0].upper == 0.);
    Ok(())
}
