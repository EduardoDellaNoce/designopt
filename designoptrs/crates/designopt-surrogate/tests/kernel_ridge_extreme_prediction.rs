//! Kernel ridge prediction at extreme radial-basis scales.

use designopt_surrogate::{
    KernelRidgeOptions, KernelRidgeSurrogate, PredictionModel, RegressionKernel, Result,
    TrainableModel, kernel_matrix,
};
use ndarray::Array2;

/// A large gamma keeps an accurate one-center radial prediction when the coordinate squares are subnormal.
#[test]
fn radial_prediction_retains_accuracy_for_subnormal_coordinate_squares() -> Result<()> {
    let width = 32768;
    let coordinate = f64::from_bits((486_u64 << 52) | (1_u64 << 50));
    let training = Array2::zeros((1, width));
    let responses = Array2::ones((1, 1));
    let query = Array2::from_elem((1, width), coordinate);
    let mut model = KernelRidgeSurrogate::new(KernelRidgeOptions {
        alpha: 1.0,
        gamma: Some(f64::MAX),
        standardize: false,
        ..Default::default()
    });
    model.fit(training.view(), responses.view())?;
    let actual = model.predict(query.view())?.mean[[0, 0]];
    let stable = kernel_matrix(
        query.view(),
        training.view(),
        RegressionKernel::RadialBasis,
        f64::MAX,
        3,
        1.0,
    )?[[0, 0]];
    // The one-point response 1 with alpha 1 has coefficient 1/2, so the mean is half the stable public kernel.
    // One fitted term and response scale 1 give the approved absolute mean budget 16384*EPSILON.
    assert!((actual - 0.5 * stable).abs() <= 16384.0 * f64::EPSILON);
    Ok(())
}
