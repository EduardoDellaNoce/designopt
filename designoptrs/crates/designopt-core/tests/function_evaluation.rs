//! Numerical callback modes preserve sample axes, declared empty shapes, and typed errors.

use designopt_core::parallel::WorkerCount;
use designopt_core::{
    DesignOptError, SampleEvaluationMode, evaluate_samples, evaluate_samples_per_row,
};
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

/// A thread-safe per-row model on one or three threads gives the serial per-row values and the
/// error of the lowest failing row.
///
/// Regression: a parallel per-row adapter that stores rows out of order, skips a shape check, or
/// reports the error of a later row than the serial loop does.
#[test]
fn threaded_per_row_evaluation_keeps_values_and_the_first_row_error() {
    let samples = Array2::from_shape_fn((12, 2), |(row, column)| (row * 2 + column) as f64);
    // Row 4 returns a nonfinite value, row 6 a wrong shape, and row 9 a model error.
    let model = |point: ArrayViewD<'_, f64>| -> designopt_core::Result<ArrayD<f64>> {
        match point[0] as usize {
            8 if point[1] > 100.0 => Ok(array![f64::NAN, 0.0].into_dyn()),
            12 if point[1] > 100.0 => Ok(array![1.0].into_dyn()),
            18 if point[1] > 100.0 => Err(DesignOptError::Numerical("row 9 failed".into())),
            _ => Ok(array![point.sum(), point[0] * point[1]].into_dyn()),
        }
    };
    let mut serial_model = |point: ArrayViewD<'_, f64>| model(point);
    let expected = evaluate_samples(
        &mut serial_model,
        samples.view(),
        SampleEvaluationMode::PerRow,
        None,
    )
    .unwrap();
    for workers in [1, 3] {
        let workers = WorkerCount::new(workers).unwrap();
        assert_eq!(
            evaluate_samples_per_row(&model, samples.view(), Some(&[2]), workers).unwrap(),
            expected
        );
    }
    // Mark rows 4, 6, and 9 so that they fail; each first failure leaves only later failures.
    for (rows, message) in [
        (&[4, 6, 9][..], "per-row function outputs must be finite"),
        (&[6, 9][..], "per-row function output dimensions must match"),
        (&[9][..], "row 9 failed"),
    ] {
        let mut marked = samples.clone();
        for row in rows {
            marked[[*row, 1]] += 1000.0;
        }
        let serial = evaluate_samples(
            &mut serial_model,
            marked.view(),
            SampleEvaluationMode::PerRow,
            None,
        )
        .unwrap_err();
        assert!(serial.to_string().contains(message), "{serial}");
        for workers in [1, 3] {
            let workers = WorkerCount::new(workers).unwrap();
            assert_eq!(
                evaluate_samples_per_row(&model, marked.view(), None, workers).unwrap_err(),
                serial
            );
        }
    }
}
