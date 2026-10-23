//! Caller stencils, mutable grouped adapters, and stored-value reuse protect the Python numerical utility contracts.

use designopt_core::{
    DerivativeOrder, DesignOptError, StencilDifferentiationOptions, StencilDifferentiationPlan,
    StencilFunction, StencilStepSize, differentiate_stencil, gradient_from_function_values,
};
use ndarray::{Array2, ArrayView2, Axis, array};

/// One adapter call shares a full Hessian plan across coupled outputs and a zero-column group.
#[test]
fn grouped_hessians_share_a_mutable_adapter_and_allow_trace_suppression() {
    let mut model_calls = 0;
    let mut adapter_calls = 0;
    let mut model = |points: ArrayView2<'_, f64>| {
        model_calls += 1;
        let values = Array2::from_shape_fn((points.nrows(), 2), |(row, column)| {
            let x = points[(row, 0)];
            let y = points[(row, 1)];
            if column == 0 {
                x * x + x * y + 2.0 * y * y
            } else {
                x - y
            }
        });
        Ok(vec![values, Array2::zeros((points.nrows(), 0))])
    };
    let mut adapter = |function: &mut dyn StencilFunction, points: ArrayView2<'_, f64>| {
        adapter_calls += 1;
        function.evaluate(points)
    };
    let options = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![0.001]),
        retain_evaluation_trace: false,
        ..Default::default()
    };
    let result = differentiate_stencil(
        array![[2.0, 3.0]].view(),
        &mut model,
        DerivativeOrder::Hessian,
        &options,
        Some(&mut adapter),
    )
    .unwrap();
    assert_eq!(model_calls, 1);
    assert_eq!(adapter_calls, 1);
    assert_eq!(result.len(), 2);
    let hessian = result[0].hessian.as_ref().unwrap();
    for (index, expected) in [(0, 2.0), (1, 1.0), (2, 1.0), (3, 4.0)] {
        assert!((hessian[[0, 0, index / 2, index % 2]] - expected).abs() < 1e-7);
    }
    assert!((result[0].jacobian[[0, 0, 0]] - 7.0).abs() < 1e-8);
    assert!((result[0].jacobian[[0, 0, 1]] - 14.0).abs() < 1e-8);
    assert_eq!(result[0].evaluation_points.dim(), (0, 2));
    assert_eq!(result[0].function_values.dim(), (0, 2));
    assert_eq!(result[1].jacobian.shape(), &[1, 0, 2]);
    assert_eq!(result[1].hessian.as_ref().unwrap().shape(), &[1, 0, 2, 2]);
}

/// A forward plan reuses one shared base response and exposes its exact stored-gradient block layout.
#[test]
fn forward_stencil_reuses_a_shared_base_and_stored_responses() {
    let options = StencilDifferentiationOptions {
        relative_points: array![0.0, 1.0],
        step_size: StencilStepSize::Fixed(array![0.125, 0.25]),
        ..Default::default()
    };
    let plan = StencilDifferentiationPlan::new(
        array![[2.0, 3.0]].view(),
        DerivativeOrder::Jacobian,
        &options,
    )
    .unwrap();
    assert!(plan.has_base_point());
    assert_eq!(plan.block_size(), 3);
    assert_eq!(
        plan.evaluation_points(),
        &array![[2.0, 3.0], [2.125, 3.0], [2.0, 3.25]]
    );
    let values = plan
        .evaluation_points()
        .sum_axis(Axis(1))
        .insert_axis(Axis(1));
    let result = plan.from_function_values(values.view()).unwrap();
    let reused = gradient_from_function_values(
        values.view(),
        plan.has_base_point(),
        plan.first_coefficients().view(),
        plan.step_sizes().view(),
    )
    .unwrap();
    assert_eq!(result.jacobian, reused);
    assert_eq!(
        result.jacobian.iter().copied().collect::<Vec<_>>(),
        vec![1.0, 1.0]
    );
    let automatic = StencilDifferentiationPlan::new(
        array![[0.0]].view(),
        DerivativeOrder::Jacobian,
        &StencilDifferentiationOptions {
            relative_points: array![0.0, 1.0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(automatic.step_sizes()[[0, 0]], f64::EPSILON.sqrt());
}

/// Scaled and far-offset Hessian stencils retain polynomial moments and remove large constant response offsets.
#[test]
fn selected_hessian_stencils_preserve_polynomial_moments_and_constant_responses() {
    for (relative, step) in [
        (array![-1.0, 0.0, 1.0], 1.0),
        (array![-1e8, 0.0, 1e8], 1e-8),
        (array![-1.0, 0.0, 1.0, 1e5], 1.0),
    ] {
        let options = StencilDifferentiationOptions {
            relative_points: relative,
            step_size: StencilStepSize::Fixed(array![step]),
            ..Default::default()
        };
        let mut model = |points: ArrayView2<'_, f64>| {
            Ok(vec![Array2::from_shape_fn(
                (points.nrows(), 3),
                |(row, column)| match column {
                    0 => 1.0,
                    1 => points[(row, 0)].powi(2),
                    _ => 1.0 + points[(row, 0)].powi(2),
                },
            )])
        };
        let result = differentiate_stencil(
            array![[0.0]].view(),
            &mut model,
            DerivativeOrder::Hessian,
            &options,
            None,
        )
        .unwrap();
        for (column, expected) in [0.0, 2.0, 2.0].into_iter().enumerate() {
            assert!(
                (result[0].hessian.as_ref().unwrap()[[0, column, 0, 0]] - expected).abs() < 1e-10
            );
            assert!(result[0].jacobian[[0, column, 0]].abs() < 1e-10);
        }
    }
    let options = StencilDifferentiationOptions {
        relative_points: array![-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        step_size: StencilStepSize::Fixed(array![1.0]),
        ..Default::default()
    };
    let mut constant =
        |points: ArrayView2<'_, f64>| Ok(vec![Array2::from_elem((points.nrows(), 2), 1e6)]);
    let result = differentiate_stencil(
        array![[0.0, 0.0]].view(),
        &mut constant,
        DerivativeOrder::Hessian,
        &options,
        None,
    )
    .unwrap();
    assert!(result[0].jacobian.iter().all(|value| *value == 0.0));
    assert!(
        result[0]
            .hessian
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| *value == 0.0)
    );
}

/// Empty dimensions retain their declared axes, and invalid numerical plans fail before callbacks.
#[test]
fn empty_stencil_batches_keep_shapes_and_invalid_steps_do_not_call_models() {
    for shape in [(0, 2), (2, 0)] {
        for order in [DerivativeOrder::Jacobian, DerivativeOrder::Hessian] {
            let mut model =
                |points: ArrayView2<'_, f64>| Ok(vec![Array2::zeros((points.nrows(), 3))]);
            let result = differentiate_stencil(
                Array2::<f64>::zeros(shape).view(),
                &mut model,
                order,
                &Default::default(),
                None,
            )
            .unwrap();
            assert_eq!(result[0].jacobian.shape(), &[shape.0, 3, shape.1]);
        }
    }
    let mut calls = 0;
    let mut model = |points: ArrayView2<'_, f64>| {
        calls += 1;
        Ok(vec![Array2::zeros((points.nrows(), 1))])
    };
    for (sample, order, step) in [
        (0.0, DerivativeOrder::Jacobian, 1e-310),
        (0.0, DerivativeOrder::Hessian, 1e-160),
        (1e20, DerivativeOrder::Jacobian, 1e-6),
    ] {
        let settings = StencilDifferentiationOptions {
            step_size: StencilStepSize::Fixed(array![step]),
            ..Default::default()
        };
        assert!(matches!(
            differentiate_stencil(array![[sample]].view(), &mut model, order, &settings, None),
            Err(DesignOptError::Numerical(_))
        ));
    }
    assert_eq!(calls, 0);
    let mut empty_groups = |_: ArrayView2<'_, f64>| Ok(Vec::new());
    assert!(matches!(
        differentiate_stencil(
            array![[0.0]].view(),
            &mut empty_groups,
            DerivativeOrder::Jacobian,
            &Default::default(),
            None
        ),
        Err(DesignOptError::Evaluation(_))
    ));
}
