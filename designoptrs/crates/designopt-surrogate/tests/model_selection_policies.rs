//! Model-selection policies retain held-out row order, explicit training sets, and failure evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_surrogate::{
    CrossValidationOptions, DesignOptError, LinearSurrogate, ModelCandidate, ModelSelectionOptions,
    Prediction, PredictionModel, Result, SurrogateModel, TrainableModel, TrainingData,
    ValidationPlan, ValidationSplit, cross_validate, select_model,
};
use ndarray::{Array2, ArrayView2, array};
use std::{cell::RefCell, rc::Rc};

/// Small deterministic model with predictions indexed by the finite query's first coordinate.
struct ReferenceModel {
    response: [f64; 4],
    fits: Rc<RefCell<Vec<Vec<usize>>>>,
    fail: bool,
    training: Option<TrainingData>,
}

impl PredictionModel for ReferenceModel {
    /// Return one configured response per row, allowing row-order checks independent of fitting mathematics.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        Prediction::new(
            Array2::from_shape_fn((samples.nrows(), 1), |(i, _)| {
                self.response[samples[[i, 0]] as usize]
            }),
            None,
            None,
        )
    }
}

impl TrainableModel for ReferenceModel {
    /// Record the exact selected training rows before succeeding or returning a controlled numerical failure.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fits
            .borrow_mut()
            .push(samples.column(0).iter().map(|&v| v as usize).collect());
        if self.fail {
            return Err(DesignOptError::Numerical(
                "controlled candidate fit failure".into(),
            ));
        }
        self.training = Some(TrainingData::from_arrays(samples, measures, None)?);
        Ok(())
    }
}

impl SurrogateModel for ReferenceModel {
    /// Borrow the accepted data retained by the final successful fit.
    fn training_data(&self) -> Option<&TrainingData> {
        self.training.as_ref()
    }
}

/// Create independent reference models that share only a test-owned fit log.
fn candidate(
    name: &str,
    response: [f64; 4],
    fits: &Rc<RefCell<Vec<Vec<usize>>>>,
    fail: bool,
) -> ModelCandidate {
    let fits = fits.clone();
    ModelCandidate::new(name, move || {
        Box::new(ReferenceModel {
            response,
            fits: fits.clone(),
            fail,
            training: None,
        })
    })
}

/// The deliberately restricted training sets omit other available nonvalidation observations.
fn restricted_plan() -> ValidationPlan {
    ValidationPlan::new(
        4,
        vec![
            ValidationSplit {
                training_indices: vec![2],
                validation_indices: vec![0, 1],
            },
            ValidationSplit {
                training_indices: vec![0],
                validation_indices: vec![2, 3],
            },
        ],
    )
    .unwrap()
}

/// Default selection options with one explicit fold plan.
fn planned(plan: &ValidationPlan) -> ModelSelectionOptions {
    ModelSelectionOptions {
        plan: Some(plan.clone()),
        ..ModelSelectionOptions::default()
    }
}

/// Mean squared and mean absolute errors select different models, after original-order reconstruction.
#[test]
fn custom_scalar_loss_changes_selection_and_preserves_complete_row_order() {
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let y = Array2::zeros((4, 1));
    let fits = Rc::new(RefCell::new(Vec::new()));
    let mut candidates = [
        candidate("A", [0.0, 0.0, 0.0, 4.0], &fits, false),
        candidate("B", [1.5; 4], &fits, false),
    ];
    let mse = select_model(
        &mut candidates,
        x.view(),
        y.view(),
        &planned(&restricted_plan()),
        None,
    )
    .unwrap();
    assert_eq!(mse.selected_index, 1);
    assert_eq!(mse.scores[0].loss, Some(4.0));
    assert_eq!(mse.scores[1].loss, Some(2.25));
    assert_eq!(mse.model_fits, 5);
    assert_eq!(
        &*fits.borrow(),
        &[vec![2], vec![0], vec![2], vec![0], vec![0, 1, 2, 3]]
    );
    fits.borrow_mut().clear();
    // Reverse the fold and held-out row orders. The scorer still receives original accepted-row order.
    let reversed = ValidationPlan::new(
        4,
        vec![
            ValidationSplit {
                training_indices: vec![0],
                validation_indices: vec![3, 2],
            },
            ValidationSplit {
                training_indices: vec![2],
                validation_indices: vec![1, 0],
            },
        ],
    )
    .unwrap();
    let mut scored = Vec::new();
    let absolute_weights = [1.0; 4];
    let mut mae = |truth: ArrayView2<'_, f64>, predicted: ArrayView2<'_, f64>| {
        assert_eq!(truth, y.view());
        scored.push(predicted.column(0).to_vec());
        Ok((0..4)
            .map(|i| absolute_weights[i] * (truth[[i, 0]] - predicted[[i, 0]]).abs())
            .sum::<f64>()
            / 4.0)
    };
    let selected = select_model(
        &mut candidates,
        x.view(),
        y.view(),
        &planned(&reversed),
        Some(&mut mae),
    )
    .unwrap();
    assert_eq!(selected.selected_index, 0);
    assert_eq!(selected.scores[0].loss, Some(1.0));
    assert_eq!(selected.scores[1].loss, Some(1.5));
    assert_eq!(
        scored,
        vec![vec![0.0; 4], vec![0.0, 0.0, 0.0, 4.0], vec![1.5; 4]]
    );
    assert_eq!(selected.model_fits, 5);
    assert_eq!(selected.model.training_data().unwrap().samples, x);
}

/// Invalid plans, budget violations, conflicting groups, and bad scorer preflight never fit a model.
#[test]
fn policy_validation_rejects_bad_indices_coverage_and_preflight_before_fitting() {
    let split = |train: &[usize], validation: &[usize]| ValidationSplit {
        training_indices: train.into(),
        validation_indices: validation.into(),
    };
    assert!(ValidationPlan::new(usize::MAX, vec![split(&[1], &[0]), split(&[0], &[1])]).is_err());
    for folds in [
        vec![split(&[0], &[0, 1]), split(&[0], &[2, 3])],
        vec![split(&[2], &[0, 0]), split(&[0], &[1, 2, 3])],
        vec![split(&[2], &[0, 1]), split(&[0], &[1, 2, 3])],
        vec![split(&[2], &[0, 1]), split(&[0], &[2])],
        vec![split(&[4], &[0, 1]), split(&[0], &[2, 3])],
        vec![split(&[2], &[0, 1]), split(&[0], &[2, 4])],
        vec![split(&[2, 2], &[0, 1]), split(&[0], &[2, 3])],
        vec![split(&[], &[0, 1]), split(&[0], &[2, 3])],
    ] {
        assert!(ValidationPlan::new(4, folds).is_err());
    }
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let y = Array2::zeros((4, 1));
    let fits = Rc::new(RefCell::new(Vec::new()));
    let mut candidates = [candidate("healthy", [0.0; 4], &fits, false)];
    let plan = restricted_plan();
    assert!(
        select_model(
            &mut candidates,
            x.view(),
            y.view(),
            &ModelSelectionOptions {
                validation: CrossValidationOptions {
                    partition: Some(vec![0, 0, 1, 1]),
                    ..CrossValidationOptions::default()
                },
                plan: Some(plan.clone()),
                ..ModelSelectionOptions::default()
            },
            None
        )
        .is_err()
    );
    assert!(
        select_model(
            &mut candidates,
            x.view(),
            y.view(),
            &planned(&ValidationPlan::new(2, vec![split(&[1], &[0]), split(&[0], &[1])]).unwrap()),
            None
        )
        .is_err()
    );
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid = |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| Ok(value);
        assert!(matches!(
            select_model(
                &mut candidates,
                x.view(),
                y.view(),
                &planned(&plan),
                Some(&mut invalid)
            ),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    assert!(fits.borrow().is_empty());
}

/// Failed fitting retains candidate evidence and actual attempted counts; loss callback failures propagate.
#[test]
fn candidate_failure_evidence_and_callback_error_boundaries_remain_truthful() {
    let x = array![[0.0], [f64::NAN], [1.0], [2.0], [3.0]];
    let y = Array2::zeros((5, 1));
    let fits = Rc::new(RefCell::new(Vec::new()));
    let mut candidates = [
        candidate("failed", [0.0; 4], &fits, true),
        candidate("healthy", [0.0; 4], &fits, false),
    ];
    let result = select_model(
        &mut candidates,
        x.view(),
        y.view(),
        &planned(&restricted_plan()),
        None,
    )
    .unwrap();
    assert_eq!(result.selected_index, 1);
    assert_eq!(result.model_fits, 4);
    assert_eq!(fits.borrow().len(), 4);
    assert!(result.scores[0].loss.is_none());
    assert!(
        result.scores[0]
            .numerical_failure
            .as_ref()
            .unwrap()
            .contains("controlled")
    );
    assert_eq!(result.model.training_data().unwrap().samples.nrows(), 4);
    fits.borrow_mut().clear();
    let mut calls = 0;
    let mut callback_failure = |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| {
        calls += 1;
        if calls == 1 {
            Ok(0.0)
        } else {
            Err(DesignOptError::Numerical("caller loss failure".into()))
        }
    };
    assert!(
        matches!(select_model(&mut candidates[1..], x.view(), y.view(), &planned(&restricted_plan()), Some(&mut callback_failure)), Err(DesignOptError::Numerical(message)) if message=="caller loss failure")
    );
    assert_eq!(fits.borrow().len(), 2);
    for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        fits.borrow_mut().clear();
        let mut calls = 0;
        let mut invalid_score = |_: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| {
            calls += 1;
            Ok(if calls == 1 { 0.0 } else { nonfinite })
        };
        assert!(matches!(
            select_model(
                &mut candidates[1..],
                x.view(),
                y.view(),
                &planned(&restricted_plan()),
                Some(&mut invalid_score),
            ),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert_eq!(fits.borrow().len(), 2);
    }
    // The unchanged default selector still accepts raw-row group labels and applies weighted MSE.
    let defaults = ModelSelectionOptions {
        validation: CrossValidationOptions {
            partition: Some(vec![7, 99, 7, 2, 2]),
            diagnostic_weights: Some(array![1.0, 0.0, 1.0, 1.0, 0.0]),
            ..CrossValidationOptions::default()
        },
        ..ModelSelectionOptions::default()
    };
    let weighted = select_model(&mut candidates[1..], x.view(), y.view(), &defaults, None).unwrap();
    assert_eq!(weighted.scores[0].loss, Some(0.0));
    assert_eq!(weighted.model_fits, 3);
}

/// Without the all-rows fit, cross-validation returns no model and one fit less, with the same held-out evidence.
/// Every fold of a linear model reports the same predictor count, so the adjusted R-squared stays available.
/// Model selection always needs the all-rows model, so it rejects the option instead of ignoring it.
/// Protects against a skipped fit that changes predictions or metrics, or an option that selection ignores.
#[test]
fn cross_validation_without_the_all_rows_fit_keeps_the_held_out_evidence() {
    let x = Array2::from_shape_fn((10, 2), |(i, j)| ((3 * i + 5 * j) % 10) as f64 / 9.0);
    let y = Array2::from_shape_fn((10, 1), |(i, _)| {
        1.0 + 2.0 * x[[i, 0]] - x[[i, 1]] + 0.1 * (i as f64).sin()
    });
    let refit = cross_validate(
        LinearSurrogate::default,
        x.view(),
        y.view(),
        &CrossValidationOptions::default(),
    )
    .unwrap();
    let options = CrossValidationOptions {
        refit_all_rows: false,
        ..CrossValidationOptions::default()
    };
    let skipped = cross_validate(LinearSurrogate::default, x.view(), y.view(), &options).unwrap();
    assert!(refit.model.is_some() && skipped.model.is_none());
    assert_eq!(skipped.model_fits, refit.model_fits - 1);
    assert_eq!(skipped.predictions, refit.predictions);
    assert_eq!(skipped.metrics.mse, refit.metrics.mse);
    assert_eq!(
        skipped.metrics.adjusted_r_squared,
        refit.metrics.adjusted_r_squared
    );
    let mut candidates = vec![ModelCandidate::new("linear", || {
        Box::new(LinearSurrogate::default())
    })];
    let selection = ModelSelectionOptions {
        validation: options,
        ..ModelSelectionOptions::default()
    };
    assert!(matches!(
        select_model(&mut candidates, x.view(), y.view(), &selection, None),
        Err(DesignOptError::InvalidInput(_))
    ));
}
