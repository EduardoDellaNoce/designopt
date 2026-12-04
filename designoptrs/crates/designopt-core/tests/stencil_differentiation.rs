//! Caller stencils, mutable grouped adapters, and stored-value reuse protect the Python numerical utility contracts.

use designopt_core::{
    DerivativeOrder, DesignOptError, StencilDifferentiationOptions, StencilDifferentiationPlan,
    StencilFunction, StencilStepSize, differentiate_stencil, gradient_from_function_values,
};
use ndarray::{Array2, ArrayView2, Axis, array};

/// Fixed coordinates need no representable perturbation, even when relative scaling rounds to zero.
#[test]
fn unused_fixed_coordinate_steps_do_not_block_declared_output_shapes() {
    let options = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![1e-200]),
        typical_x: Some(array![1e-200]),
        lower_bound: Some(array![0.0]),
        upper_bound: Some(array![0.0]),
        ..Default::default()
    };
    let mut calls = 0;
    let mut model = |points: ArrayView2<'_, f64>| {
        calls += 1;
        assert_eq!(points.dim(), (0, 1));
        Ok(vec![Array2::zeros((0, 1))])
    };
    let result = differentiate_stencil(
        array![[0.0]].view(),
        &mut model,
        DerivativeOrder::Hessian,
        &options,
        None,
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert!(result[0].jacobian.iter().all(|value| *value == 0.0));
    assert!(
        result[0]
            .hessian
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| *value == 0.0)
    );

    let options = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![1e-200, 0.125]),
        typical_x: Some(array![1e-200, 1.0]),
        lower_bound: Some(array![0.0, f64::NEG_INFINITY]),
        upper_bound: Some(array![0.0, f64::INFINITY]),
        ..Default::default()
    };
    let mut model = |points: ArrayView2<'_, f64>| {
        assert_eq!(points.dim(), (3, 2));
        assert!(points.column(0).iter().all(|value| *value == 0.0));
        Ok(vec![Array2::from_shape_fn(
            (points.nrows(), 1),
            |(row, _)| points[[row, 1]].powi(2),
        )])
    };
    let result = differentiate_stencil(
        array![[0.0, 1.0]].view(),
        &mut model,
        DerivativeOrder::Hessian,
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result[0].jacobian[[0, 0, 0]], 0.0);
    assert_eq!(result[0].jacobian[[0, 0, 1]], 2.0);
    assert_eq!(result[0].hessian.as_ref().unwrap()[[0, 0, 1, 1]], 2.0);
}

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
        use_relative_step_size: false,
        ..Default::default()
    };
    let plan = StencilDifferentiationPlan::new(
        array![[2.0, 3.0]].view(),
        DerivativeOrder::Jacobian,
        &options,
    )
    .unwrap();
    let layout = &plan.sample_layouts()[0];
    assert_eq!(layout.base_row, Some(0));
    assert_eq!(layout.size, 3);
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
        layout.base_row.is_some(),
        layout.coordinates[0]
            .as_ref()
            .unwrap()
            .first_coefficients
            .view(),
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

/// An automatic Hessian step uses the second-derivative weights and stays accurate.
#[test]
fn automatic_hessian_step_balances_second_derivative_rounding() {
    let plan = StencilDifferentiationPlan::new(
        array![[1.0, 0.0]].view(),
        DerivativeOrder::Hessian,
        &StencilDifferentiationOptions {
            step_size: StencilStepSize::Automatic,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(plan.step_sizes()[[0, 1]], f64::EPSILON.powf(0.25));
    let values = plan
        .evaluation_points()
        .map_axis(Axis(1), |row| (row[0] + 0.5 * row[1]).exp())
        .insert_axis(Axis(1));
    let hessian = plan
        .from_function_values(values.view())
        .unwrap()
        .hessian
        .unwrap();
    let expected = [[1.0, 0.5], [0.5, 0.25]];
    for row in 0..2 {
        for column in 0..2 {
            let exact = std::f64::consts::E * expected[row][column];
            // A first-derivative step, eps^(1/3), gives relative errors near 1e-5 here.
            assert!((hessian[[0, 0, row, column]] - exact).abs() <= 1e-7 * exact);
        }
    }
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
    let settings = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![1e-6]),
        use_relative_step_size: false,
        ..Default::default()
    };
    assert!(matches!(
        differentiate_stencil(
            array![[1e20]].view(),
            &mut model,
            DerivativeOrder::Jacobian,
            &settings,
            None
        ),
        Err(DesignOptError::Numerical(_))
    ));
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

/// Relative defaults use coordinate magnitudes and typical scales, while absolute steps remain explicit.
#[test]
fn relative_steps_use_the_requested_typical_coordinate_scale() {
    let relative = StencilDifferentiationPlan::new(
        array![[0.0, 5.0]].view(),
        DerivativeOrder::Jacobian,
        &StencilDifferentiationOptions {
            step_size: StencilStepSize::Fixed(array![1e-2]),
            typical_x: Some(array![1e-3]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!((relative.step_sizes()[(0, 0)] - 1e-5).abs() < 1e-20);
    assert_eq!(relative.step_sizes()[(0, 1)], 5e-2);
    let forward = StencilDifferentiationPlan::new(
        array![[2.0, 3.0]].view(),
        DerivativeOrder::Jacobian,
        &StencilDifferentiationOptions {
            relative_points: array![0.0, 1.0],
            step_size: StencilStepSize::Fixed(array![0.1]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(forward.step_sizes(), &array![[0.2, 0.1 * 3.0]]);
    assert_eq!(forward.sample_layouts()[0].size, 3);
    let values = forward
        .evaluation_points()
        .sum_axis(Axis(1))
        .insert_axis(Axis(1));
    assert!(
        forward
            .from_function_values(values.view())
            .unwrap()
            .jacobian
            .iter()
            .all(|value| (value - 1.0).abs() < 1e-12)
    );
}

/// A lower face shifts five-point stencils; centered interior gradients omit the unused base row.
#[test]
fn bounded_stencils_keep_actual_sample_layouts_and_requested_steps() {
    let options = StencilDifferentiationOptions {
        relative_points: array![-2.0, -1.0, 0.0, 1.0, 2.0],
        step_size: StencilStepSize::Fixed(array![0.5]),
        lower_bound: Some(array![0.0]),
        upper_bound: Some(array![1.0]),
        ..Default::default()
    };
    let plan =
        StencilDifferentiationPlan::new(array![[0.0]].view(), DerivativeOrder::Hessian, &options)
            .unwrap();
    let fitted = plan.sample_layouts()[0].coordinates[0].as_ref().unwrap();
    assert_eq!(fitted.relative_points, array![0.0, 1.0, 2.0, 3.0, 4.0]);
    assert_eq!(fitted.step_size, 0.25);
    assert_eq!(plan.step_sizes(), &array![[0.5]]);
    assert!(
        plan.evaluation_points()
            .iter()
            .all(|value| (0.0..=1.0).contains(value))
    );
    let result = plan
        .from_function_values(plan.evaluation_points().mapv(|value| value * value).view())
        .unwrap();
    assert!(result.jacobian[[0, 0, 0]].abs() < 1e-12);
    assert!((result.hessian.unwrap()[[0, 0, 0, 0]] - 2.0).abs() < 1e-12);
    let varying = StencilDifferentiationPlan::new(
        array![[0.0], [0.5]].view(),
        DerivativeOrder::Jacobian,
        &StencilDifferentiationOptions {
            step_size: StencilStepSize::Fixed(array![0.125]),
            lower_bound: Some(array![0.0]),
            upper_bound: Some(array![1.0]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (
            varying.sample_layouts()[0].offset,
            varying.sample_layouts()[0].size,
            varying.sample_layouts()[0].base_row
        ),
        (0, 3, Some(0))
    );
    assert_eq!(
        (
            varying.sample_layouts()[1].offset,
            varying.sample_layouts()[1].size,
            varying.sample_layouts()[1].base_row
        ),
        (3, 2, None)
    );
}

/// Fixed coordinates have exact zero derivatives and all-fixed Hessians apply no insufficient stencil.
#[test]
fn fixed_coordinates_require_no_probes_or_applied_weights() {
    let options = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![0.125]),
        lower_bound: Some(array![1.0, f64::NEG_INFINITY]),
        upper_bound: Some(array![1.0, f64::INFINITY]),
        ..Default::default()
    };
    let mut model = |points: ArrayView2<'_, f64>| {
        assert!(points.column(0).iter().all(|value| *value == 1.0));
        Ok(vec![Array2::from_shape_fn(
            (points.nrows(), 1),
            |(row, _)| points[(row, 0)] * points[(row, 1)] + points[(row, 1)].powi(2),
        )])
    };
    let result = differentiate_stencil(
        array![[1.0, 2.0]].view(),
        &mut model,
        DerivativeOrder::Hessian,
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result[0].jacobian[[0, 0, 0]], 0.0);
    assert!((result[0].jacobian[[0, 0, 1]] - 5.0).abs() < 1e-12);
    let hessian = result[0].hessian.as_ref().unwrap();
    assert_eq!(hessian[[0, 0, 0, 0]], 0.0);
    assert_eq!(hessian[[0, 0, 0, 1]], 0.0);
    assert!((hessian[[0, 0, 1, 1]] - 2.0).abs() < 1e-12);
    let all_fixed = StencilDifferentiationOptions {
        relative_points: array![0.0, 1.0],
        lower_bound: Some(array![1.0, 2.0]),
        upper_bound: Some(array![1.0, 2.0]),
        ..Default::default()
    };
    let mut calls = 0;
    let mut empty_model = |points: ArrayView2<'_, f64>| {
        calls += 1;
        assert_eq!(points.dim(), (0, 2));
        Ok(vec![Array2::zeros((0, 1))])
    };
    let result = differentiate_stencil(
        array![[1.0, 2.0]].view(),
        &mut empty_model,
        DerivativeOrder::Hessian,
        &all_fixed,
        None,
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert!(
        result[0]
            .hessian
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| *value == 0.0)
    );
}

/// Tiny far weights retain polynomial exactness, and zero first weights add no mixed probes.
#[test]
fn nonzero_weights_and_mixed_probe_counts_follow_polynomial_support() {
    let mut square = |points: ArrayView2<'_, f64>| Ok(vec![points.mapv(|value| value * value)]);
    let result = differentiate_stencil(
        array![[0.0]].view(),
        &mut square,
        DerivativeOrder::Jacobian,
        &StencilDifferentiationOptions {
            relative_points: array![0.0, 1.0, 1e8],
            step_size: StencilStepSize::Fixed(array![1.0]),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(result[0].evaluation_points, array![[0.0], [1.0], [1e8]]);
    assert!(result[0].jacobian[[0, 0, 0]].abs() < 1e-6);
    let plan = StencilDifferentiationPlan::new(
        array![[0.0, 0.0]].view(),
        DerivativeOrder::Hessian,
        &StencilDifferentiationOptions {
            relative_points: array![-1.0, 1.0, 2.0],
            step_size: StencilStepSize::Fixed(array![1.0]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(plan.sample_layouts()[0].size, 10);
    assert_eq!(plan.sample_layouts()[0].base_row, None);
    let values = Array2::from_shape_fn((10, 1), |(row, _)| {
        plan.evaluation_points()[(row, 0)] * plan.evaluation_points()[(row, 1)]
    });
    assert!(
        (plan
            .from_function_values(values.view())
            .unwrap()
            .hessian
            .unwrap()[[0, 0, 0, 1]]
            - 1.0)
            .abs()
            < 1e-12
    );
}

/// Coincident nodes and offset distortions above 1e-6 fail before any callback work.
#[test]
fn coincident_and_materially_rounded_nodes_fail_before_model_calls() {
    let mut calls = 0;
    let mut model = |points: ArrayView2<'_, f64>| {
        calls += 1;
        Ok(vec![Array2::zeros((points.nrows(), 1))])
    };
    for (sample, step, relative) in [
        (1e16, 1.0, array![1e6, 1e6 + 1.0]),
        (1e10, 1e-2, array![-1.0, 0.0, 1.0]),
    ] {
        let error = differentiate_stencil(
            array![[0.0], [sample]].view(),
            &mut model,
            DerivativeOrder::Jacobian,
            &StencilDifferentiationOptions {
                relative_points: relative,
                step_size: StencilStepSize::Fixed(array![step]),
                use_relative_step_size: false,
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
        assert!(
            matches!(error, DesignOptError::Numerical(message) if message.contains("step_size") && message.contains("sample 1"))
        );
    }
    for options in [
        StencilDifferentiationOptions {
            lower_bound: Some(array![1.0]),
            ..Default::default()
        },
        StencilDifferentiationOptions {
            lower_bound: Some(array![f64::NAN]),
            ..Default::default()
        },
        StencilDifferentiationOptions {
            typical_x: Some(array![0.0]),
            ..Default::default()
        },
        StencilDifferentiationOptions {
            relative_points: array![0.0, 1.0, 1e200],
            step_size: StencilStepSize::Fixed(array![1.0]),
            ..Default::default()
        },
    ] {
        assert!(
            differentiate_stencil(
                array![[0.0]].view(),
                &mut model,
                DerivativeOrder::Jacobian,
                &options,
                None
            )
            .is_err()
        );
    }
    assert_eq!(calls, 0);
}

/// Sequential step division recovers finite diagonal and mixed curvature when h*h is subnormal.
#[test]
fn tiny_step_squares_do_not_reject_finite_hessians() {
    let h = 1e-160;
    let mut model = |points: ArrayView2<'_, f64>| {
        Ok(vec![Array2::from_shape_fn(
            (points.nrows(), 2),
            |(row, output)| {
                let x = points[(row, 0)] / h;
                let y = points[(row, 1)] / h;
                1e-300 * if output == 0 { x * x } else { x * y }
            },
        )])
    };
    let result = differentiate_stencil(
        array![[0.0, 0.0]].view(),
        &mut model,
        DerivativeOrder::Hessian,
        &StencilDifferentiationOptions {
            step_size: StencilStepSize::Fixed(array![h]),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let hessian = result[0].hessian.as_ref().unwrap();
    assert!((hessian[[0, 0, 0, 0]] / 2e20 - 1.0).abs() < 1e-12);
    assert!((hessian[[0, 1, 0, 1]] / 1e20 - 1.0).abs() < 1e-12);
}
