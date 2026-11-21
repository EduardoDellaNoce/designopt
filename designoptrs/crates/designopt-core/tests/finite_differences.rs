//! Polynomial derivatives protect signal stencils, bounded Jacobians, Hessians, and work budgets.

use designopt_core::{
    DerivativeOrder, DesignBox, DesignOptError, DifferentiationOptions, DifferentiationTermination,
    differentiate, finite_differences_coefficients, finite_differences_derivative,
};
use ndarray::{Array1, Array2, ArrayView2, array};

/// Shifted endpoint stencils reproduce cubic signal derivatives and retain significant tiny weights.
#[test]
fn polynomial_signal_derivatives_are_correct_at_endpoints_and_interior() {
    let positions = Array1::linspace(-1.0, 1.0, 9);
    let values = positions.mapv(|x: f64| x.powi(3) + 2.0 * x.powi(2));
    let derivative = finite_differences_derivative(values.view(), 0.25, 1, 5).unwrap();
    for (&x, &value) in positions.iter().zip(derivative.iter()) {
        assert!((value - (3.0 * x.powi(2) + 4.0 * x)).abs() < 1e-12);
    }
    let weights = finite_differences_coefficients(array![0.0, 1.0, 1e8].view(), 1).unwrap();
    let quadratic_slope = weights[1] + weights[2] * 1e16;
    assert!(quadratic_slope.abs() < 1e-7);
    assert!(finite_differences_coefficients(array![0.0, 0.0].view(), 1).is_err());
}

/// Tiny node offsets are normalized upward so coefficient products do not underflow unnecessarily.
#[test]
fn tiny_finite_stencil_nodes_retain_representable_polynomial_slopes() {
    let offsets = array![-2e-200, -1e-200, 0.0, 1e-200, 2e-200];
    let weights = finite_differences_coefficients(offsets.view(), 1).unwrap();
    let slope: f64 = weights
        .iter()
        .zip(offsets.iter())
        .map(|(weight, offset)| weight * offset)
        .sum();
    assert!((slope - 1.0).abs() < 1e-14);
    assert!(weights.iter().all(|weight| weight.is_finite()));
}

/// One-sided bounded stencils recover analytic mixed curvature and zero allowed-motion fixed derivatives.
#[test]
fn bounded_derivatives_recover_coupling_and_fixed_coordinate_behavior() {
    let samples = array![[0.0, 1.0, 4.0], [1.0, 2.0, 4.0]];
    let bounds = DesignBox::new(array![0.0, 1.0, 4.0], array![1.0, 2.0, 4.0]).unwrap();
    let mut quadratic = |rows: ArrayView2<'_, f64>| {
        assert!(bounds.contains(rows).unwrap().iter().all(|inside| *inside));
        Ok(Array2::from_shape_fn((rows.nrows(), 2), |(row, output)| {
            let x = rows[(row, 0)];
            let y = rows[(row, 1)];
            if output == 0 {
                x * x + 3.0 * x * y + 2.0 * y * y + 7.0 * rows[(row, 2)]
            } else {
                x - y
            }
        }))
    };
    let options = DifferentiationOptions {
        bounds: Some(bounds.clone()),
        evaluation_batch_size: 3,
        retain_diagnostics: true,
        ..Default::default()
    };
    let result = differentiate(
        samples.view(),
        &mut quadratic,
        DerivativeOrder::Hessian,
        &options,
    )
    .unwrap();
    assert_eq!(result.jacobian.dim(), (2, 2, 3));
    assert_eq!(result.evaluations, 18);
    let hessian = result.hessian.unwrap();
    for sample in 0..2 {
        let x = samples[(sample, 0)];
        let y = samples[(sample, 1)];
        assert!((result.jacobian[(sample, 0, 0)] - (2.0 * x + 3.0 * y)).abs() < 1e-8);
        assert!((result.jacobian[(sample, 0, 1)] - (3.0 * x + 4.0 * y)).abs() < 1e-8);
        assert_eq!(result.jacobian[(sample, 0, 2)], 0.0);
        for (first, second, expected) in [(0, 0, 2.0), (0, 1, 3.0), (1, 0, 3.0), (1, 1, 4.0)] {
            assert!((hessian[(sample, 0, first, second)] - expected).abs() < 1e-5);
        }
        assert_eq!(hessian[(sample, 0, 2, 2)], 0.0);
    }
    let diagnostics = result.diagnostics.unwrap();
    assert_eq!(diagnostics.points.dim(), (18, 3));
    assert_eq!(diagnostics.batches, 6);
    assert!(
        diagnostics
            .step_size
            .column(2)
            .iter()
            .all(|step| *step == 0.0)
    );
}

/// Derivative budgets retain complete samples and reject unrepresentable stencils before model invocation.
#[test]
fn derivative_budgets_and_unrepresentable_nodes_do_not_claim_completion() {
    let mut model = |rows: ArrayView2<'_, f64>| Ok(rows.mapv(|value| value * value));
    let options = DifferentiationOptions {
        max_evaluations: Some(3),
        ..Default::default()
    };
    let result = differentiate(
        array![[1.0], [2.0]].view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &options,
    )
    .unwrap();
    assert_eq!(
        result.termination,
        DifferentiationTermination::EvaluationBudgetExhausted
    );
    assert_eq!(result.evaluations, 3);
    assert_eq!(result.jacobian.dim(), (1, 1, 1));
    assert!((result.jacobian[(0, 0, 0)] - 2.0).abs() < 1e-9);
    let options = DifferentiationOptions {
        step_size: Some(array![1e-6]),
        use_relative_step_size: false,
        ..Default::default()
    };
    let mut forbidden = |_: ArrayView2<'_, f64>| -> designopt_core::Result<Array2<f64>> {
        panic!("invalid stencil must fail before model evaluation")
    };
    assert!(matches!(
        differentiate(
            array![[1e16]].view(),
            &mut forbidden,
            DerivativeOrder::Jacobian,
            &options
        ),
        Err(DesignOptError::Numerical(_))
    ));
}

/// Consecutive sample stencils share model calls up to the batch size, without changing any derivative.
/// Protects against a regression to one model call per base sample, which multiplies host-callback cost.
#[test]
fn consecutive_sample_stencils_share_model_calls_up_to_the_batch_size() {
    let samples = array![[0.5, 1.0], [1.5, -2.0], [2.0, 0.25]];
    let derivatives = |batch_size: usize| {
        let mut call_rows = Vec::new();
        let mut model = |rows: ArrayView2<'_, f64>| {
            call_rows.push(rows.nrows());
            Ok(Array2::from_shape_fn((rows.nrows(), 1), |(row, _)| {
                rows[(row, 0)] * rows[(row, 0)] * rows[(row, 1)]
            }))
        };
        let options = DifferentiationOptions {
            evaluation_batch_size: batch_size,
            retain_diagnostics: true,
            ..Default::default()
        };
        let result = differentiate(
            samples.view(),
            &mut model,
            DerivativeOrder::Jacobian,
            &options,
        )
        .unwrap();
        (result, call_rows)
    };
    // Each two-coordinate Jacobian stencil has five rows.
    let (shared, shared_calls) = derivatives(1024);
    assert_eq!(shared_calls, vec![15]);
    let (paired, paired_calls) = derivatives(10);
    assert_eq!(paired_calls, vec![10, 5]);
    assert_eq!(paired.diagnostics.as_ref().unwrap().batches, 2);
    let (split, split_calls) = derivatives(2);
    assert_eq!(split_calls, vec![2, 2, 1, 2, 2, 1, 2, 2, 1]);
    for other in [&paired, &split] {
        assert_eq!(other.jacobian, shared.jacobian);
        assert_eq!(other.values, shared.values);
        assert_eq!(other.evaluations, 15);
    }
}
