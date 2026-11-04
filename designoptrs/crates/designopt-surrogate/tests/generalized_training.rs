//! Boxed-model contracts for direct quadratic observation weights.

use designopt_surrogate::{
    DesignOptError, LinearOptions, LinearSurrogate, PolynomialOptions, PolynomialSurrogate,
    SurrogateModel, TrainableModel,
};
use ndarray::{Array2, array};

/// Boxed linear fitting uses the retained quadratic matrix directly and preserves a fit after invalid replacement weights.
#[test]
fn boxed_linear_quadratic_weights_filter_both_axes_and_preserve_ridge_scale() {
    let samples = array![[1.0], [f64::NAN], [2.0]];
    let measures = array![[1.0], [99.0], [0.0]];
    let weights = array![[2.0, 0.0, 1.0], [0.0, 3.0, 0.0], [1.0, 0.0, 2.0]];
    let mut model: Box<dyn SurrogateModel> = Box::new(LinearSurrogate::new(LinearOptions {
        include_intercept: false,
        ridge: 2.0,
        ..LinearOptions::default()
    }));

    TrainableModel::fit_generalized(&mut model, samples.view(), measures.view(), weights.view())
        .unwrap();
    // The accepted rows give x^T W y = 4 and x^T W x = 14. Ridge adds 2.
    // The fitted coefficient is 4 / 16. Inverting W would instead give zero.
    let query = array![[2.0]];
    let fitted = model.predict(query.view()).unwrap();
    assert!((fitted.mean[[0, 0]] - 0.5).abs() < 1e-12);
    assert_eq!(model.training_data().unwrap().accepted_rows, vec![0, 2]);

    let invalid_weights = array![[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [2.0, 0.0, 1.0]];
    let error = TrainableModel::fit_generalized(
        &mut model,
        samples.view(),
        measures.view(),
        invalid_weights.view(),
    )
    .unwrap_err();
    assert!(matches!(error, DesignOptError::InvalidInput(_)));
    assert_eq!(model.predict(query.view()).unwrap(), fitted);
}

/// Models without matrix-weight support reject boxed calls and retain their preceding predictions.
#[test]
fn boxed_unsupported_quadratic_weights_return_input_error_without_refitting() {
    let samples = array![[0.0], [1.0], [2.0]];
    let measures = array![[1.0], [3.0], [5.0]];
    let mut model: Box<dyn TrainableModel> =
        Box::new(PolynomialSurrogate::new(PolynomialOptions {
            degree: 1,
            ..PolynomialOptions::default()
        }));
    model.fit(samples.view(), measures.view()).unwrap();
    let query = array![[0.5]];
    let fitted = model.predict(query.view()).unwrap();
    let error = TrainableModel::fit_generalized(
        &mut model,
        samples.view(),
        array![[10.0], [20.0], [30.0]].view(),
        Array2::eye(3).view(),
    )
    .unwrap_err();

    assert!(matches!(
        error,
        DesignOptError::InvalidInput(message) if message.contains("does not support generalized training weights")
    ));
    assert_eq!(model.predict(query.view()).unwrap(), fitted);
}
