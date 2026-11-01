//! Protect the new kernel learner's epsilon loss, normalized weights, defaults, and retained finite observations.

use designopt_surrogate::*;
use ndarray::{Array1, Array2, array};

/// Common weight scaling and zero-weight outliers leave the feature geometry, defaults, and predictions unchanged.
#[test]
fn relative_kernel_weights_drop_zero_rows_before_resolving_defaults() {
    let x = Array2::from_shape_fn((9, 2), |(i, j)| if j == 0 { i as f64 } else { 7.0 });
    let y = Array2::from_shape_fn((9, 1), |(i, _)| (i as f64 / 8.0).powi(2));
    let options = RandomFeatureKernelOptions {
        n_components: Some(16),
        ..Default::default()
    };
    let mut plain = RandomFeatureKernelSurrogate::new(options.clone());
    plain.fit(x.view(), y.view()).unwrap();
    let mut scaled = RandomFeatureKernelSurrogate::new(options.clone());
    scaled
        .fit_weighted(x.view(), y.view(), Some(Array1::from_elem(9, 3.0).view()))
        .unwrap();
    let padded_x = Array2::from_shape_fn((11, 2), |(i, j)| {
        if i < 9 {
            x[[i, j]]
        } else if j == 0 {
            20.0 + i as f64
        } else {
            99.0
        }
    });
    let padded_y = Array2::from_shape_fn((11, 1), |(i, _)| if i < 9 { y[[i, 0]] } else { 100.0 });
    let weights = array![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    let mut padded = RandomFeatureKernelSurrogate::new(options);
    padded
        .fit_weighted(padded_x.view(), padded_y.view(), Some(weights.view()))
        .unwrap();
    let query = array![[0.5, 7.0], [4.5, 7.0], [7.5, 8.0]];
    assert_eq!(
        plain.predict(query.view()).unwrap(),
        scaled.predict(query.view()).unwrap()
    );
    assert_eq!(
        plain.predict(query.view()).unwrap(),
        padded.predict(query.view()).unwrap()
    );
    let evidence = padded.diagnostics.as_ref().unwrap();
    assert_eq!(evidence.center, array![4.0, 7.0]);
    assert!((evidence.scale[0] - 7.5_f64.sqrt()).abs() < 1e-12);
    assert_eq!(evidence.scale[1], 1.0);
    assert_eq!(evidence.positive_weight_rows, 9);
    assert_eq!(padded.training_data().unwrap().samples.nrows(), 11);
    assert_eq!(
        evidence.outputs[0].epsilon,
        plain.diagnostics.as_ref().unwrap().outputs[0].epsilon
    );
    let previous = padded.predict(query.view()).unwrap();
    assert!(
        padded
            .update(array![[f64::INFINITY, 7.0]].view(), array![[1.0]].view())
            .is_err()
    );
    assert_eq!(padded.predict(query.view()).unwrap(), previous);
}

/// Weak regularization reaches the epsilon tube. A short budget retains truthful nonconvergence evidence.
#[test]
fn epsilon_insensitive_fit_reports_optimality_and_iteration_limits() {
    let x = Array2::from_shape_fn((9, 1), |(i, _)| i as f64 / 8.0);
    let y = x.mapv(|v| v * v);
    let mut model = RandomFeatureKernelSurrogate::new(RandomFeatureKernelOptions {
        regularization: Some(1e-8),
        maximum_iterations: 100_000,
        ..Default::default()
    });
    model.fit(x.view(), y.view()).unwrap();
    let evidence = &model.diagnostics.as_ref().unwrap().outputs[0];
    let prediction = model.predict(x.view()).unwrap();
    let largest = prediction
        .mean
        .iter()
        .zip(y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        largest <= evidence.epsilon + 1e-3,
        "largest residual {largest}, epsilon {}",
        evidence.epsilon
    );
    assert!(prediction.standard_deviation.is_none());
    model.options.maximum_iterations = 1;
    model.options.tolerance = 1e-15;
    model.fit(x.view(), y.view()).unwrap();
    let evidence = &model.diagnostics.as_ref().unwrap().outputs[0];
    assert!(!evidence.converged);
    assert_eq!(
        evidence.termination,
        RandomFeatureTermination::IterationLimit
    );
    assert_eq!(evidence.iterations, 1);
}
