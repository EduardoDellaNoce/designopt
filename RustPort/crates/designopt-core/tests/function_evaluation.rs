//! Numerical callback modes preserve sample axes, declared empty shapes, and typed errors.

use designopt_core::{DesignOptError, SampleEvaluationMode, evaluate_samples};
use ndarray::{Array2, ArrayD, ArrayViewD, Axis, IxDyn, array};

/// Vectorized and per-row callbacks produce identical sample-major vector outputs with their expected input ranks.
#[test]
fn vectorized_and_per_row_evaluation_keep_design_response_pairing() {
    let samples = array![[1.0, 2.0], [3.0, 4.0]];
    let mut batch = |points: ArrayViewD<'_, f64>| {
        assert_eq!(points.ndim(), 2);
        Ok(points.sum_axis(Axis(1)))
    };
    let values = evaluate_samples(
        &mut batch,
        samples.view(),
        SampleEvaluationMode::Vectorized,
        None,
    )
    .unwrap();
    assert_eq!(values, array![[3.0], [7.0]].into_dyn());
    let mut row = |point: ArrayViewD<'_, f64>| {
        assert_eq!(point.ndim(), 1);
        Ok(ArrayD::from_elem(IxDyn(&[]), point.sum()))
    };
    assert_eq!(
        evaluate_samples(
            &mut row,
            samples.view(),
            SampleEvaluationMode::PerRow,
            Some(&[])
        )
        .unwrap(),
        values
    );
    let mut calls = 0;
    let mut forbidden = |_: ArrayViewD<'_, f64>| {
        calls += 1;
        Err(DesignOptError::Evaluation(
            "empty row callback was called".into(),
        ))
    };
    let empty = evaluate_samples(
        &mut forbidden,
        Array2::zeros((0, 2)).view(),
        SampleEvaluationMode::PerRow,
        Some(&[2, 3]),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[0, 2, 3]);
    assert_eq!(calls, 0);
}

/// Invalid row counts, nonfinite outputs, and missing empty-batch declarations remain distinct from callback failures.
#[test]
fn function_output_validation_rejects_inconsistent_or_nonfinite_results() {
    let mut scalar = |_: ArrayViewD<'_, f64>| Ok(ArrayD::from_elem(IxDyn(&[]), 1.0));
    assert!(matches!(
        evaluate_samples(
            &mut scalar,
            array![[1.0], [2.0]].view(),
            SampleEvaluationMode::Vectorized,
            None
        ),
        Err(DesignOptError::Evaluation(_))
    ));
    assert!(matches!(
        evaluate_samples(
            &mut scalar,
            Array2::zeros((0, 1)).view(),
            SampleEvaluationMode::PerRow,
            None
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_samples(
            &mut scalar,
            Array2::zeros((0, 1)).view(),
            SampleEvaluationMode::PerRow,
            Some(&[isize::MAX as usize, 2]),
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
    let mut nonfinite = |_: ArrayViewD<'_, f64>| Ok(array![f64::INFINITY].into_dyn());
    assert!(matches!(
        evaluate_samples(
            &mut nonfinite,
            array![[1.0]].view(),
            SampleEvaluationMode::Vectorized,
            None
        ),
        Err(DesignOptError::Evaluation(_))
    ));
    let mut failed =
        |_: ArrayViewD<'_, f64>| Err(DesignOptError::Numerical("supplied failure".into()));
    assert!(
        matches!(evaluate_samples(&mut failed,array![[1.0]].view(),SampleEvaluationMode::Vectorized,None),Err(DesignOptError::Numerical(message)) if message=="supplied failure")
    );
}
