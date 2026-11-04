//! Stored evaluation reuse preserves block order, dimensions, and literal supplied weights.

use designopt_core::gradient_from_function_values;
use ndarray::{Array2, array};

/// One shared base response serves both coordinates, and multiple outputs retain their order.
#[test]
fn stored_forward_blocks_reconstruct_multiple_output_jacobians() {
    // f(x,y) = [x*x + 3*y, x-y] at [2,4], with forward steps [0.5, 0.25].
    let values = array![[16.0, -2.0], [18.25, -1.5], [16.75, -2.25]];
    let result = gradient_from_function_values(
        values.view(),
        true,
        array![-1.0, 1.0].view(),
        array![[0.5, 0.25]].view(),
    )
    .unwrap();
    assert_eq!(result.shape(), &[1, 2, 2]);
    assert_eq!(result[[0, 0, 0]], 4.5);
    assert_eq!(result[[0, 0, 1]], 3.0);
    assert_eq!(result[[0, 1, 0]], 1.0);
    assert_eq!(result[[0, 1, 1]], -1.0);
    let empty = gradient_from_function_values(
        Array2::zeros((0, 2)).view(),
        false,
        array![-0.5, 0.5].view(),
        Array2::zeros((0, 3)).view(),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[0, 2, 3]);
}

/// General weights keep a tiny constant contribution instead of assuming every supplied stencil annihilates constants.
#[test]
fn supplied_nonzero_weight_sums_are_retained_and_invalid_blocks_fail() {
    let contribution = 2.0_f64.powi(-60);
    let values = array![[1.0], [1.0], [1.0]];
    let weights = array![1.0, contribution, -1.0];
    let result =
        gradient_from_function_values(values.view(), false, weights.view(), array![[1.0]].view())
            .unwrap();
    assert_eq!(result[[0, 0, 0]], contribution);
    assert!(
        gradient_from_function_values(
            values.view(),
            true,
            array![-1.0, 1.0].view(),
            array![[1.0]].view()
        )
        .is_err()
    );
    assert!(
        gradient_from_function_values(
            array![[1.0], [2.0]].view(),
            false,
            array![-1.0, 1.0].view(),
            array![[f64::from_bits(1)]].view()
        )
        .is_err()
    );
}

/// A positive subnormal step remains usable when its stored weighted response scales with it.
#[test]
fn subnormal_steps_reconstruct_finite_stored_gradients() {
    let result = gradient_from_function_values(
        array![[-1e-310], [1e-310]].view(),
        false,
        array![-0.5, 0.5].view(),
        array![[1e-310]].view(),
    )
    .unwrap();
    assert!((result[[0, 0, 0]] - 1.0).abs() < 1e-12);
}
