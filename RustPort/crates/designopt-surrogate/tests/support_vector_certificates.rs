//! Behavior tests for the convergence certificates of the support-vector dual solvers.
//!
//! Each test uses weights or tolerances at the edge of binary64 arithmetic. There, rounded updates leave an
//! equality residual or a gradient error, and a solver can report convergence for a point that is not near optimal.

use designopt_surrogate::*;
use ndarray::{Array1, Array2, array};

/// Protects against an SVR certificate that ignores an equality residual when the kernel is zero.
/// Three zero designs with a linear kernel give a zero kernel matrix, so the old allowance `2 K_max r` was zero.
/// Weights 1e16, 1e16, 1 leave a residual of 1 with every dual variable at a bound. The old solver reported
/// convergence with intercept 0, the middle of the bounded interval. The unique optimal constant response is -1,
/// the weighted median of the responses 1, -1, -2. The feasibility repair frees a zero variable and finds it.
#[test]
fn svr_repair_of_a_residual_that_changes_bound_membership_finds_the_optimal_intercept() {
    let x = Array2::zeros((3, 1));
    let y = array![[1.0], [-1.0], [-2.0]];
    let weights = array![1e16, 1e16, 1.0];
    let mut model = SupportVectorSurrogate::new(SupportVectorRegressionOptions {
        kernel: RegressionKernel::Linear,
        c: 1.0,
        epsilon: 0.0,
        standardize: false,
        ..SupportVectorRegressionOptions::default()
    });
    model
        .fit_weighted(x.view(), y.view(), Some(weights.view()))
        .unwrap();
    let evidence = &model.diagnostics[0];
    assert!(evidence.converged);
    assert_eq!(evidence.equality_residual, 0.0);
    let prediction = model.predict(x.view()).unwrap().mean;
    assert!(
        prediction.iter().all(|&value| value == -1.0),
        "{prediction}"
    );
}

/// Protects against an SVR equality residual that ordinary summation erases.
/// With a radial kernel on zero designs and weights 1e16, 1, 1e16, the stored coefficients are
/// `[1e16, -1, -1e16]`. Their exact sum is -1, but `1e16 - 1` rounds to `1e16`, so ordinary summation gave 0,
/// and the solver reported convergence. Coefficients near 1e16 also make the recomputed gradient uncertain by
/// far more than the tolerance, so no certificate is possible.
#[test]
fn svr_equality_residual_is_exact_and_blocks_convergence_at_extreme_weights() {
    let x = Array2::zeros((3, 1));
    let y = array![[1.0], [-2.0], [-1.0]];
    let weights = array![1e16, 1.0, 1e16];
    let options = SupportVectorRegressionOptions {
        gamma: Some(1.0),
        ..SupportVectorRegressionOptions::default()
    };
    let strict = SupportVectorSurrogate::new(options.clone()).fit_weighted(
        x.view(),
        y.view(),
        Some(weights.view()),
    );
    assert!(strict.is_err());
    let mut model = SupportVectorSurrogate::new(SupportVectorRegressionOptions {
        allow_nonconvergence: true,
        ..options
    });
    model
        .fit_weighted(x.view(), y.view(), Some(weights.view()))
        .unwrap();
    let evidence = &model.diagnostics[0];
    assert!(!evidence.converged);
    assert_eq!(evidence.equality_residual, 1.0);
}

/// Protects against a two-class SVM certificate that ignores an equality residual that changes bound membership.
/// Zero designs with a linear kernel make every score equal to its label. Unbalanced weights 1e16, 1, 1e16, 2 and
/// `C = 5e15` give bounds near `[1e16, 1, 1e16, 2]`. The old solver stored a point with `sum(y alpha) = 1`,
/// reported a residual of 2 from ordinary summation, and certified a gap of 0 with offset 0. The positive class has
/// one more unit of bound, so the unique optimal offset is +1. The repair frees the positive coefficient of bound 2.
#[test]
fn two_class_svm_repair_finds_the_optimal_offset_for_unbalanced_extreme_weights() {
    let x = Array2::zeros((4, 1));
    let labels = array![true, false, false, true];
    let weights = array![1e16, 1.0, 1e16, 2.0];
    let mut model = SvmClassifier::new(SvmClassifierOptions {
        kernel: RegressionKernel::Linear,
        c: 5e15,
        standardize: false,
        balance_classes: false,
        hyperparameter_trials: None,
        ..SvmClassifierOptions::default()
    });
    model
        .fit(x.view(), labels.view(), Some(weights.view()))
        .unwrap();
    let evidence = model.diagnostics.as_ref().unwrap();
    assert!(evidence.converged);
    assert_eq!(evidence.equality_residual, 0.0);
    let decision = model.classify(x.view()).unwrap().decision;
    assert!(decision.iter().all(|&value| value == 1.0), "{decision}");
}

/// Protects against a one-class SVM certificate below the rounding of its own gradient.
/// Three identical designs with `nu = 1` and tolerance 1e-20 gave a gap of 0 and a residual of 0, and the old solver
/// reported convergence. The recomputed gradient is uncertain by about 1e-16, so a tolerance of 1e-20 cannot be
/// certified. The old equality `sum(alpha) = 1` was also infeasible, because three bounds of `fl(1/3)` sum to
/// `1 - 2^-54`. The equality now requires the exact sum of the prior weights, which the start meets, so the default
/// tolerance certifies convergence with a residual of exactly zero.
#[test]
fn one_class_svm_does_not_certify_a_tolerance_below_its_rounding_allowance() {
    let x = array![[1.0], [1.0], [1.0]];
    let labels = array![true, true, true];
    let options = SvmClassifierOptions {
        kernel: RegressionKernel::Linear,
        standardize: false,
        nu: 1.0,
        tolerance: 1e-20,
        ..SvmClassifierOptions::default()
    };
    assert!(
        SvmClassifier::new(options.clone())
            .fit(x.view(), labels.view(), None)
            .is_err()
    );
    let mut relaxed = SvmClassifier::new(SvmClassifierOptions {
        allow_nonconvergence: true,
        ..options.clone()
    });
    relaxed.fit(x.view(), labels.view(), None).unwrap();
    assert!(!relaxed.diagnostics.as_ref().unwrap().converged);
    let mut default_tolerance = SvmClassifier::new(SvmClassifierOptions {
        tolerance: SvmClassifierOptions::default().tolerance,
        ..options
    });
    default_tolerance
        .fit(x.view(), labels.view(), None)
        .unwrap();
    let evidence = default_tolerance.diagnostics.as_ref().unwrap();
    assert!(evidence.converged);
    assert_eq!(evidence.equality_residual, 0.0);
}

/// Protects against a certificate whose rounding allowance underflows to zero.
/// Fifteen rows `sqrt(7 eta)` and one zero row, with `eta` the smallest subnormal number, give kernel entries `7 eta`.
/// Each product with a coefficient `1/16` underflows to zero, so the gradient, the gap, and the old allowance were zero.
/// The old solver reported convergence after zero updates, while the exact gap is `6.5625 eta`, above the tolerance
/// `eta`. The allowance now holds the underflow error of each product, so no certificate is possible.
#[test]
fn one_class_svm_does_not_certify_a_gap_that_underflow_hides() {
    let eta = f64::from_bits(1);
    let mut x = Array2::from_elem((16, 1), (7.0 * eta).sqrt());
    x[[15, 0]] = 0.0;
    let labels = Array1::from_elem(16, true);
    let options = SvmClassifierOptions {
        kernel: RegressionKernel::Linear,
        nu: 0.5,
        standardize: false,
        hyperparameter_trials: None,
        tolerance: eta,
        ..SvmClassifierOptions::default()
    };
    assert!(
        SvmClassifier::new(options.clone())
            .fit(x.view(), labels.view(), None)
            .is_err()
    );
    let mut relaxed = SvmClassifier::new(SvmClassifierOptions {
        allow_nonconvergence: true,
        ..options
    });
    relaxed.fit(x.view(), labels.view(), None).unwrap();
    assert!(!relaxed.diagnostics.as_ref().unwrap().converged);
}
