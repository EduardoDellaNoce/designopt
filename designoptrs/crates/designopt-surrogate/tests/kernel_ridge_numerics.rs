//! Public kernel ridge behavior proposed for the component's integration-test folder.
//! These tests require only the published model traits and finite, small numerical fixtures.

use designopt_surrogate::{
    KernelRidgeOptions, KernelRidgeSurrogate, PredictionModel, RegressionKernel, Result,
    SurrogateModel, TrainableModel,
};
use ndarray::{Array2, arr1, arr2};

/// Positive regularization solves the stated weighted equation for two active rows and a zero-weight row.
/// A closed two-by-two solve supplies independent means for two responses and four finite query rows.
#[test]
fn radial_weighted_means_match_the_regularized_equation() -> Result<()> {
    let samples = arr2(&[[-1.0], [1.0], [3.0]]);
    let responses = arr2(&[[1.5, -0.25], [-0.75, 2.0], [100.0, -200.0]]);
    let weights = arr1(&[1.0, 4.0, 0.0]);
    let queries = arr2(&[[-1.0], [0.0], [1.0], [2.0]]);
    let mut model = KernelRidgeSurrogate::new(KernelRidgeOptions {
        alpha: 0.5,
        gamma: Some(0.25),
        standardize: false,
        ..Default::default()
    });
    model.fit_weighted(samples.view(), responses.view(), Some(weights.view()))?;
    assert_eq!(model.numerical_rank, Some(3));
    assert_eq!(
        model.training_data().unwrap().sample_weights.as_ref(),
        Some(&weights)
    );
    let means = model.predict(queries.view())?.mean;
    let cross = 2.0 * (-1.0_f64).exp();
    let determinant = 1.5 * 4.5 - cross * cross;
    let a_infinity = 4.5 + cross;
    let inverse_infinity = (4.5 + cross) / determinant;
    let rounding = 512.0 * f64::EPSILON / (1.0 - 512.0 * f64::EPSILON);
    for output in 0..responses.ncols() {
        let b0 = responses[[0, output]];
        let b1 = 2.0 * responses[[1, output]];
        let c0 = (4.5 * b0 - cross * b1) / determinant;
        let c1 = (1.5 * b1 - cross * b0) / determinant;
        // The inverse norm converts an arithmetic residual budget into coefficient error.
        let coefficient_budget = rounding
            * inverse_infinity
            * (a_infinity * c0.abs().max(c1.abs()) + b0.abs().max(b1.abs()) + 1.0);
        // Query coefficients have total magnitude at most sqrt(1)+sqrt(4)=3.
        let mean_budget = 3.0 * coefficient_budget + rounding * (c0.abs() + 2.0 * c1.abs());
        for row in 0..queries.nrows() {
            let coordinate = queries[[row, 0]];
            let first = (-0.25 * (coordinate + 1.0).powi(2)).exp();
            let second = (-0.25 * (coordinate - 1.0).powi(2)).exp();
            let expected = first * c0 + second * (2.0 * c1);
            assert!((means[[row, output]] - expected).abs() <= mean_budget);
        }
    }
    Ok(())
}

/// Duplicate rows keep the original singular-value cutoff: unresolved directions remain rank deficient.
/// Three identical finite coordinates have one kernel direction at zero or tiny alpha and three at alpha=1e-8.
#[test]
fn duplicate_radial_rows_keep_the_numerical_rank_cutoff() -> Result<()> {
    let samples = Array2::zeros((3, 1));
    let responses = arr2(&[[1.0], [2.0], [-1.0]]);
    for (alpha, expected_rank) in [(0.0, 1), (f64::EPSILON, 1), (1.0e-8, 3)] {
        let mut model = KernelRidgeSurrogate::new(KernelRidgeOptions {
            alpha,
            standardize: false,
            ..Default::default()
        });
        model.fit(samples.view(), responses.view())?;
        assert_eq!(model.numerical_rank, Some(expected_rank));
    }
    Ok(())
}

/// Protects the truthful rank of the checked Cholesky route of linear and polynomial kernels.
/// A well-conditioned system reports full rank and matches the closed-form two-by-two solve.
/// A linear kernel of rank one with a negligible alpha keeps the SVD rank one, so no certificate claims rank three.
#[test]
fn linear_and_polynomial_kernel_ridge_keep_the_regularized_solution_and_rank() -> Result<()> {
    let samples = arr2(&[[1.0], [2.0]]);
    let responses = arr2(&[[1.0], [-2.0]]);
    let query = 0.5;
    for (kernel, coefficient) in [
        (RegressionKernel::Linear, 0.0),
        (RegressionKernel::Polynomial, 1.0),
        (RegressionKernel::Polynomial, -1.0),
    ] {
        let mut model = KernelRidgeSurrogate::new(KernelRidgeOptions {
            kernel,
            alpha: 1.0,
            gamma: Some(1.0),
            degree: 2,
            coefficient,
            standardize: false,
        });
        model.fit(samples.view(), responses.view())?;
        assert_eq!(model.numerical_rank, Some(2));
        let kernel_value = |a: f64, b: f64| match kernel {
            RegressionKernel::Linear => a * b,
            _ => (a * b + coefficient).powi(2),
        };
        // Solve (K + I) c = y in closed form, then predict sum_i k(query, x_i) c_i.
        let (k11, k12, k22) = (
            kernel_value(1.0, 1.0) + 1.0,
            kernel_value(1.0, 2.0),
            kernel_value(2.0, 2.0) + 1.0,
        );
        let determinant = k11 * k22 - k12 * k12;
        let c1 = (k22 * 1.0 - k12 * -2.0) / determinant;
        let c2 = (k11 * -2.0 - k12 * 1.0) / determinant;
        let expected = kernel_value(query, 1.0) * c1 + kernel_value(query, 2.0) * c2;
        let mean = model.predict(arr2(&[[query]]).view())?.mean[[0, 0]];
        assert!((mean - expected).abs() <= 1e-12 * (1.0 + expected.abs()));
    }
    let mut rank_one = KernelRidgeSurrogate::new(KernelRidgeOptions {
        kernel: RegressionKernel::Linear,
        alpha: 1.0e-30,
        standardize: false,
        ..Default::default()
    });
    rank_one.fit(
        arr2(&[[1.0], [2.0], [3.0]]).view(),
        arr2(&[[1.0], [2.0], [3.0]]).view(),
    )?;
    assert_eq!(rank_one.numerical_rank, Some(1));
    Ok(())
}

/// An invalid replacement fit preserves the last accepted data, rank, and prediction bits.
/// Both fits use finite two-column responses; the replacement fails because alpha is negative.
#[test]
fn rejected_kernel_ridge_refit_keeps_the_accepted_model() -> Result<()> {
    let samples = arr2(&[[-1.0], [0.0], [1.0]]);
    let responses = arr2(&[[1.0, -1.0], [0.0, 2.0], [1.0, 1.0]]);
    let queries = arr2(&[[-0.5], [0.5]]);
    let mut model = KernelRidgeSurrogate::new(KernelRidgeOptions {
        alpha: 0.5,
        standardize: false,
        ..Default::default()
    });
    model.fit(samples.view(), responses.view())?;
    let before = model.predict(queries.view())?.mean;
    let data = model.training_data().cloned();
    let rank = model.numerical_rank;
    model.options.alpha = -1.0;
    assert!(model.fit(samples.view(), responses.view()).is_err());
    assert_eq!(model.training_data(), data.as_ref());
    assert_eq!(model.numerical_rank, rank);
    let after = model.predict(queries.view())?.mean;
    for (&actual, &expected) in after.iter().zip(before.iter()) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    Ok(())
}
