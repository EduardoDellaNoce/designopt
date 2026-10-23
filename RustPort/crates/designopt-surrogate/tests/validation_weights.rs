//! Independent fitting/reporting weights and exact correlated observation blocks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_surrogate::*;
use ndarray::{Array2, ArrayView1, ArrayView2, array};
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

/// Two contiguous held-out groups keep the independent-weight arithmetic easy to inspect.
fn groups() -> CrossValidationOptions {
    CrossValidationOptions {
        partition: Some(vec![0, 0, 1, 1]),
        shuffle: false,
        ..CrossValidationOptions::default()
    }
}

/// Changing diagnostics changes only reporting; changing fitting weights changes fitted responses.
#[test]
fn independent_vectors_change_fitting_and_reporting_separately() {
    let x = Array2::zeros((4, 1));
    let y = array![[0.0], [2.0], [4.0], [8.0]];
    let weights = ValidationWeightOptions {
        training_weights: Some(ValidationTrainingWeights::Observation(array![
            1.0, 3.0, 2.0, 1.0
        ])),
        diagnostic_weights: Some(array![1.0, 0.0, 2.0, 1.0]),
        ..ValidationWeightOptions::default()
    };
    let result = cross_validate_with_weights(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &groups(),
        &weights,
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
        result.model.predict(array![[0.0]].view()).unwrap().mean[[0, 0]],
        22.0 / 7.0,
    );
    assert_eq!(result.model_fits, 3);
    assert_eq!(
        result.model.training_data().unwrap().sample_weights,
        Some(array![1.0, 3.0, 2.0, 1.0])
    );
    let different_diagnostics = cross_validate_with_weights(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &groups(),
        &ValidationWeightOptions {
            diagnostic_weights: None,
            ..weights.clone()
        },
    )
    .unwrap();
    assert_eq!(different_diagnostics.predictions, result.predictions);
    close(different_diagnostics.metrics.mse[0], 1585.0 / 72.0);
    let ordinary_fit = cross_validate_with_weights(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &groups(),
        &ValidationWeightOptions {
            training_weights: None,
            ..weights
        },
    )
    .unwrap();
    close(ordinary_fit.predictions[[0, 0]], 6.0);
    close(ordinary_fit.predictions[[2, 0]], 1.0);
    close(ordinary_fit.metrics.mse[0], 103.0 / 4.0);
    close(
        ordinary_fit
            .model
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

/// Correlations multiply residuals directly, and both filtering/folding select observation pairs.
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
    let result = cross_validate_with_weights(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &groups(),
        &ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(matrix)),
            ..ValidationWeightOptions::default()
        },
    )
    .unwrap();
    close(result.predictions[[0, 0]], 5.0);
    close(result.predictions[[2, 0]], 8.0 / 7.0);
    close(
        result.model.predict(array![[0.0]].view()).unwrap().mean[[0, 0]],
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
    let result = cross_validate_with_weights(
        || recorded(&records, false),
        x.view(),
        y.view(),
        &CrossValidationOptions {
            partition: Some(vec![8, 999, 8, 2, 2]),
            ..CrossValidationOptions::default()
        },
        &ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(matrix)),
            diagnostic_weights: Some(array![1.0, 99.0, 0.0, 2.0, 1.0]),
            ..ValidationWeightOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.accepted_rows, vec![0, 2, 3, 4]);
    assert_eq!(result.model_fits, 3);
    close(result.metrics.mse[0], 5.0);
    let retained = result.model.training_data().unwrap();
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
    let weights = ValidationWeightOptions {
        training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(matrix.clone())),
        diagnostic_weights: Some(array![1.0, 2.0, 3.0, 4.0]),
        maximum_model_fits: 5,
        ..ValidationWeightOptions::default()
    };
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
    let records = Rc::new(RefCell::new(Vec::new()));
    let bad_records = records.clone();
    let good_records = records.clone();
    let mut candidates = [
        ModelCandidate::new("failed", move || Box::new(recorded(&bad_records, true))),
        ModelCandidate::new("healthy", move || Box::new(recorded(&good_records, false))),
    ];
    assert!(
        select_model_with_weights(
            &mut candidates,
            x.view(),
            y.view(),
            &ModelSelectionOptions::default(),
            Some(&plan),
            None,
            &ValidationWeightOptions {
                maximum_model_fits: 4,
                ..weights.clone()
            },
        )
        .is_err()
    );
    assert!(
        select_model_with_weights(
            &mut candidates,
            x.view(),
            y.view(),
            &ModelSelectionOptions {
                maximum_model_fits: 4,
                ..ModelSelectionOptions::default()
            },
            Some(&plan),
            None,
            &weights,
        )
        .is_err()
    );
    assert!(
        records.borrow().is_empty(),
        "planned upper bounds must reject before even a failing candidate fit"
    );
    let result = select_model_with_weights(
        &mut candidates,
        x.view(),
        y.view(),
        &ModelSelectionOptions::default(),
        Some(&plan),
        None,
        &weights,
    )
    .unwrap();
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
    assert!(
        matches!(select_model_with_weights(&mut candidates[1..],x.view(),y.view(),&ModelSelectionOptions::default(),Some(&plan),Some(&mut fail_loss),&weights),Err(DesignOptError::Numerical(message)) if message=="custom loss error")
    );
    assert_eq!(records.borrow().len(), 2);
}

/// Ambiguous options, budgets, matrix shape/limits, and empty diagnostic folds fail before any factory.
#[test]
fn independent_weight_preflight_and_unsupported_matrix_models_are_explicit() {
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let y = x.clone();
    let calls = Cell::new(0);
    let factory = || {
        calls.set(calls.get() + 1);
        LinearSurrogate::default()
    };
    let matrix = Array2::eye(4);
    for weights in [
        ValidationWeightOptions {
            diagnostic_weights: Some(array![1.0, 1.0, 0.0, 0.0]),
            ..ValidationWeightOptions::default()
        },
        ValidationWeightOptions {
            maximum_model_fits: 2,
            ..ValidationWeightOptions::default()
        },
        ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(matrix.clone())),
            maximum_matrix_entries: 15,
            ..ValidationWeightOptions::default()
        },
        ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(Array2::zeros((
                4, 3,
            )))),
            ..ValidationWeightOptions::default()
        },
        ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(Array2::zeros((
                4, 4,
            )))),
            ..ValidationWeightOptions::default()
        },
        ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(array![
                [1.0, 0.5, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ])),
            ..ValidationWeightOptions::default()
        },
        ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(array![
                [f64::NAN, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ])),
            ..ValidationWeightOptions::default()
        },
        ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::Observation(array![
                1.0, -1.0, 1.0, 1.0
            ])),
            ..ValidationWeightOptions::default()
        },
    ] {
        assert!(
            cross_validate_with_weights(factory, x.view(), y.view(), &groups(), &weights).is_err()
        );
    }
    assert!(
        cross_validate_with_weights(
            factory,
            x.view(),
            y.view(),
            &CrossValidationOptions {
                sample_weights: Some(ndarray::Array1::ones(4)),
                ..groups()
            },
            &ValidationWeightOptions::default()
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);
    let unsupported = cross_validate_with_weights(
        PolynomialSurrogate::default,
        x.view(),
        y.view(),
        &groups(),
        &ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(matrix)),
            ..ValidationWeightOptions::default()
        },
    );
    assert!(
        matches!(unsupported,Err(DesignOptError::InvalidInput(message)) if message.contains("support")&&message.contains("generalized"))
    );
    let mut indefinite = Array2::eye(4);
    indefinite[[2, 2]] = -1.0;
    let rejected = cross_validate_with_weights(
        factory,
        x.view(),
        y.view(),
        &groups(),
        &ValidationWeightOptions {
            training_weights: Some(ValidationTrainingWeights::QuadraticMatrix(indefinite)),
            ..ValidationWeightOptions::default()
        },
    );
    assert!(
        matches!(rejected,Err(DesignOptError::InvalidInput(message)) if message.contains("positive semidefinite"))
    );
}
