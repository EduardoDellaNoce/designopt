//! Validation weights: independent fitting and reporting weights, and exact correlated observation blocks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_surrogate::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

/// Compare finite reference results without requiring identical linear algebra trajectories.
fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() < 1e-10,
        "{actual} != {expected}"
    );
}

/// Return options with two contiguous held-out groups, which keep the weight arithmetic easy to inspect.
fn groups() -> CrossValidationOptions {
    CrossValidationOptions {
        partition: Some(vec![0, 0, 1, 1]),
        shuffle: false,
        ..CrossValidationOptions::default()
    }
}

/// Return the model-selection form of two-group options: their partition and weights.
fn selection(validation: CrossValidationOptions) -> ModelSelectionValidation {
    ModelSelectionValidation {
        partition: validation.partition,
        training_weights: validation.training_weights,
        diagnostic_weights: validation.diagnostic_weights,
        ..ModelSelectionValidation::default()
    }
}

/// Return two-group options with independent fitting and diagnostic weights.
fn weighted(
    training: Option<ValidationTrainingWeights>,
    diagnostic: Option<Array1<f64>>,
) -> CrossValidationOptions {
    CrossValidationOptions {
        training_weights: training,
        diagnostic_weights: diagnostic,
        ..groups()
    }
}

/// Changing diagnostics changes only reporting; changing fitting weights changes fitted responses.
#[test]
fn independent_vectors_change_fitting_and_reporting_separately() {
    let x = Array2::zeros((4, 1));
    let y = array![[0.0], [2.0], [4.0], [8.0]];
    let training = ValidationTrainingWeights::Observation(array![1.0, 3.0, 2.0, 1.0]);
    let diagnostic = array![1.0, 0.0, 2.0, 1.0];
    let result = cross_validate(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &weighted(Some(training.clone()), Some(diagnostic)),
    )
    .unwrap();
    for (actual, expected) in
        result
            .predictions
            .column(0)
            .iter()
            .zip([16.0 / 3.0, 16.0 / 3.0, 1.5, 1.5])
    {
        close(*actual, expected);
    }
    close(result.metrics.mse[0], 2995.0 / 144.0);
    close(
        result
            .model
            .as_ref()
            .unwrap()
            .predict(array![[0.0]].view())
            .unwrap()
            .mean[[0, 0]],
        22.0 / 7.0,
    );
    assert_eq!(result.model_fits, 3);
    assert_eq!(
        result
            .model
            .as_ref()
            .unwrap()
            .training_data()
            .unwrap()
            .sample_weights,
        Some(array![1.0, 3.0, 2.0, 1.0])
    );
    let different_diagnostics = cross_validate(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &weighted(Some(training), None),
    )
    .unwrap();
    assert_eq!(different_diagnostics.predictions, result.predictions);
    close(different_diagnostics.metrics.mse[0], 1585.0 / 72.0);
    let ordinary_fit = cross_validate(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &weighted(None, Some(array![1.0, 0.0, 2.0, 1.0])),
    )
    .unwrap();
    close(ordinary_fit.predictions[[0, 0]], 6.0);
    close(ordinary_fit.predictions[[2, 0]], 1.0);
    close(ordinary_fit.metrics.mse[0], 103.0 / 4.0);
    close(
        ordinary_fit
            .model
            .as_ref()
            .unwrap()
            .predict(array![[0.0]].view())
            .unwrap()
            .mean[[0, 0]],
        3.5,
    );
}

/// One observed native fit records the exact sample order and two-axis fitting matrix.
#[derive(Clone)]
struct MatrixFitRecord {
    designs: Vec<f64>,
    weights: Array2<f64>,
}

/// Delegate numerical fitting to the native linear model; keep test-owned matrix evidence.
struct RecordedLinear {
    inner: LinearSurrogate,
    records: Rc<RefCell<Vec<MatrixFitRecord>>>,
    fail: bool,
}

impl PredictionModel for RecordedLinear {
    /// Predict with the fitted native model without duplicating numerical fitting.
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.inner.predict(x)
    }
}

impl TrainableModel for RecordedLinear {
    /// Preserve the existing ordinary fitting capability.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.inner.fit(x, y)
    }
    /// Preserve vector fitting independently of the matrix route.
    fn fit_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.inner.fit_weighted(x, y, weights)
    }
    /// Record the exact received principal block, then use the native quadratic-weight fitter.
    fn fit_generalized(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        weights: ArrayView2<'_, f64>,
    ) -> Result<()> {
        self.records.borrow_mut().push(MatrixFitRecord {
            designs: x.column(0).to_vec(),
            weights: weights.to_owned(),
        });
        if self.fail {
            return Err(DesignOptError::Numerical(
                "controlled native matrix fit failure".into(),
            ));
        }
        self.inner.fit_generalized(x, y, weights)
    }
}

impl SurrogateModel for RecordedLinear {
    /// Borrow native retained training data after a successful fit.
    fn training_data(&self) -> Option<&TrainingData> {
        self.inner.training_data()
    }
}

/// Create independent numerical models while sharing only test-owned evidence.
fn recorded(records: &Rc<RefCell<Vec<MatrixFitRecord>>>, fail: bool) -> RecordedLinear {
    RecordedLinear {
        inner: LinearSurrogate::default(),
        records: records.clone(),
        fail,
    }
}

/// Quadratic weights multiply residual pairs directly, and filtering and folding select both observation axes.
#[test]
fn quadratic_weights_keep_native_meaning_and_both_observation_axes() {
    let x = Array2::zeros((4, 1));
    let y = array![[0.0], [2.0], [4.0], [8.0]];
    let matrix = array![
        [2.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.5],
        [0.0, 0.0, 0.5, 1.0]
    ];
    let result = cross_validate(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &weighted(
            Some(ValidationTrainingWeights::QuadraticMatrix(matrix)),
            None,
        ),
    )
    .unwrap();
    close(result.predictions[[0, 0]], 5.0);
    close(result.predictions[[2, 0]], 8.0 / 7.0);
    close(
        result
            .model
            .as_ref()
            .unwrap()
            .predict(array![[0.0]].view())
            .unwrap()
            .mean[[0, 0]],
        38.0 / 13.0,
    );
    // A nonfinite raw design removes row 1 from both observation axes, not only one matrix axis.
    let x = array![[0.0], [f64::NAN], [1.0], [2.0], [3.0]];
    let y = array![[0.0], [99.0], [2.0], [4.0], [8.0]];
    let matrix = array![
        [2.0, 0.0, 0.2, 0.3, 0.4],
        [0.0, 9.0, 0.0, 0.0, 0.0],
        [0.2, 0.0, 3.0, 0.5, 0.6],
        [0.3, 0.0, 0.5, 4.0, 0.7],
        [0.4, 0.0, 0.6, 0.7, 5.0]
    ];
    let records = Rc::new(RefCell::new(Vec::new()));
    let result = cross_validate(
        || recorded(&records, false),
        x.view(),
        y.view(),
        &CrossValidationOptions {
            partition: Some(vec![8, 999, 8, 2, 2]),
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(matrix)),
            diagnostic_weights: Some(array![1.0, 99.0, 0.0, 2.0, 1.0]),
            ..CrossValidationOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.accepted_rows, vec![0, 2, 3, 4]);
    assert_eq!(result.model_fits, 3);
    close(result.metrics.mse[0], 5.0);
    let retained = result.model.as_ref().unwrap().training_data().unwrap();
    assert_eq!(retained.accepted_rows, vec![0, 1, 2, 3]);
    assert_eq!(retained.samples, array![[0.0], [1.0], [2.0], [3.0]]);
    assert!(
        retained.sample_weights.is_none(),
        "quadratic matrices are not retained as vector weights"
    );
    let records = records.borrow();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0].designs, vec![0.0, 1.0]);
    assert_eq!(records[0].weights, array![[2.0, 0.2], [0.2, 3.0]]);
    assert_eq!(records[1].designs, vec![2.0, 3.0]);
    assert_eq!(records[1].weights, array![[4.0, 0.7], [0.7, 5.0]]);
    assert_eq!(
        records[2].weights,
        array![
            [2.0, 0.2, 0.3, 0.4],
            [0.2, 3.0, 0.5, 0.6],
            [0.3, 0.5, 4.0, 0.7],
            [0.4, 0.6, 0.7, 5.0]
        ]
    );
}

/// Matrix dispatch preserves explicit index order, failed fit counts, final fitting, and loss-error classification.
#[test]
fn matrix_selection_keeps_plan_counts_and_custom_loss_errors() {
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let y = array![[0.0], [2.0], [4.0], [8.0]];
    let matrix = array![
        [2.0, 0.2, 0.3, 0.4],
        [0.2, 3.0, 0.5, 0.6],
        [0.3, 0.5, 4.0, 0.7],
        [0.4, 0.6, 0.7, 5.0]
    ];
    let validation = weighted(
        Some(ValidationTrainingWeights::QuadraticMatrix(matrix.clone())),
        Some(array![1.0, 2.0, 3.0, 4.0]),
    );
    let plan = ValidationPlan::new(
        4,
        vec![
            ValidationSplit {
                training_indices: vec![3, 2],
                validation_indices: vec![1, 0],
            },
            ValidationSplit {
                training_indices: vec![1, 0],
                validation_indices: vec![3, 2],
            },
        ],
    )
    .unwrap();
    let options = ModelSelectionOptions {
        validation: ModelSelectionValidation {
            partition: None,
            ..selection(validation)
        },
        plan: Some(plan),
        ..ModelSelectionOptions::default()
    };
    let records = Rc::new(RefCell::new(Vec::new()));
    let bad_records = records.clone();
    let good_records = records.clone();
    let mut candidates = [
        ModelCandidate::new("failed", move || Box::new(recorded(&bad_records, true))),
        ModelCandidate::new("healthy", move || Box::new(recorded(&good_records, false))),
    ];
    let result = select_model(&mut candidates, x.view(), y.view(), &options, None).unwrap();
    assert_eq!(result.selected_index, 1);
    assert_eq!(result.model_fits, 4);
    assert!(result.scores[0].loss.is_none());
    assert!(
        result.scores[0]
            .numerical_failure
            .as_ref()
            .unwrap()
            .contains("controlled")
    );
    {
        let records = records.borrow();
        assert_eq!(records.len(), 4);
        assert_eq!(records[1].designs, vec![3.0, 2.0]);
        assert_eq!(records[1].weights, array![[5.0, 0.7], [0.7, 4.0]]);
        assert_eq!(records[2].weights, array![[3.0, 0.2], [0.2, 2.0]]);
        assert_eq!(records[3].weights, matrix);
    }
    assert_eq!(result.model.training_data().unwrap().samples, x);
    records.borrow_mut().clear();
    let mut calls = 0;
    let mut fail_loss = |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| {
        calls += 1;
        if calls == 1 {
            Ok(0.0)
        } else {
            Err(DesignOptError::Numerical("custom loss error".into()))
        }
    };
    let loss_options = ModelSelectionOptions {
        validation: ModelSelectionValidation {
            diagnostic_weights: None,
            ..options.validation.clone()
        },
        ..options.clone()
    };
    assert!(
        matches!(select_model(&mut candidates[1..], x.view(), y.view(), &loss_options, Some(&mut fail_loss)), Err(DesignOptError::Numerical(message)) if message == "custom loss error")
    );
    assert_eq!(records.borrow().len(), 2);
}

/// Malformed weights fail before any factory call, and unsupported matrix fitting is explicit.
#[test]
fn malformed_weights_fail_before_fitting_and_unsupported_matrix_models_are_explicit() {
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let y = x.clone();
    let calls = Cell::new(0);
    let factory = || {
        calls.set(calls.get() + 1);
        LinearSurrogate::default()
    };
    let matrix = Array2::eye(4);
    let quadratic = |m: Array2<f64>| Some(ValidationTrainingWeights::QuadraticMatrix(m));
    for training in [
        quadratic(Array2::zeros((4, 3))),
        quadratic(Array2::zeros((4, 4))),
        quadratic(array![
            [1.0, 0.5, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ]),
        quadratic(array![
            [f64::NAN, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ]),
        Some(ValidationTrainingWeights::Observation(array![
            1.0, -1.0, 1.0, 1.0
        ])),
    ] {
        assert!(cross_validate(factory, x.view(), y.view(), &weighted(training, None)).is_err());
    }
    assert_eq!(calls.get(), 0);
    let unsupported = cross_validate(
        PolynomialSurrogate::default,
        x.view(),
        y.view(),
        &weighted(quadratic(matrix), None),
    );
    assert!(
        matches!(unsupported,Err(DesignOptError::InvalidInput(message)) if message.contains("support")&&message.contains("generalized"))
    );
    let mut indefinite = Array2::eye(4);
    indefinite[[2, 2]] = -1.0;
    let rejected = cross_validate(
        factory,
        x.view(),
        y.view(),
        &weighted(quadratic(indefinite), None),
    );
    assert!(
        matches!(rejected,Err(DesignOptError::InvalidInput(message)) if message.contains("positive semidefinite"))
    );
}

/// A fold whose diagnostic weights are all zero reports no metrics instead of an invented value.
#[test]
fn a_fold_without_diagnostic_weight_has_no_metrics() {
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let result = cross_validate(
        LinearSurrogate::default,
        x.view(),
        x.view(),
        &weighted(None, Some(array![1.0, 1.0, 0.0, 0.0])),
    )
    .unwrap();
    assert!(result.fold_metrics[0].is_some());
    assert!(result.fold_metrics[1].is_none());
}

/// A custom selection loss owns its weighting, so output or diagnostic weights beside it are an error.
#[test]
fn custom_selection_loss_rejects_weights_it_would_ignore() {
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let mut candidates = [ModelCandidate::new("linear", || {
        Box::new(LinearSurrogate::default())
    })];
    let mut loss = |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| Ok(0.0);
    let with_outputs = ModelSelectionOptions {
        output_weights: Some(array![1.0]),
        ..ModelSelectionOptions::default()
    };
    let with_diagnostics = ModelSelectionOptions {
        validation: selection(weighted(None, Some(array![1.0, 1.0, 1.0, 1.0]))),
        ..ModelSelectionOptions::default()
    };
    for options in [with_outputs, with_diagnostics] {
        let result = select_model(
            &mut candidates,
            x.view(),
            x.view(),
            &options,
            Some(&mut loss),
        );
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    }
}
