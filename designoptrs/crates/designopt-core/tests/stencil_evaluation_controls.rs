//! The row budget, row cap per call, known base value, evaluation count, and call metadata of the
//! general stencil plan match the DesignOptPy reference vectors.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;

use designopt_core::{
    DerivativeOrder, DesignOptError, FunctionEvaluation, Result, StencilDifferentiationOptions,
    StencilDifferentiationPlan, StencilEvaluationAdapter, StencilFunction, StencilStepSize,
    differentiate_stencil,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use serde_json::Value;

/// Read one reference vector of this crate by its file name.
fn reference(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Flatten a nested JSON list of numbers in row-major order.
fn flat(value: &Value) -> Vec<f64> {
    match value {
        Value::Array(items) => items.iter().flat_map(flat).collect(),
        number => vec![number.as_f64().unwrap()],
    }
}

/// Assert `|actual - expected| <= atol + rtol * |expected|` for every entry, with equal lengths.
fn assert_close(actual: impl IntoIterator<Item = f64>, expected: &[f64], rtol: f64, atol: f64) {
    let actual: Vec<f64> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= atol + rtol * e.abs(),
            "{a} differs from {e} (rtol {rtol}, atol {atol})"
        );
    }
}

/// Evaluate f(x) = x0^2 + x1^2 + x2^2 + x0*x1 for each row, as one output group.
fn quadratic(points: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>> {
    Ok(vec![Array2::from_shape_fn(
        (points.nrows(), 1),
        |(row, _)| {
            let x = points.row(row);
            x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[0] * x[1]
        },
    )])
}

/// A known base value replaces the base row of a stencil that weights offset zero and keeps the derivative.
#[test]
fn base_value_replaces_the_base_row_with_the_same_derivative() {
    let vector = reference("G167-gradient-forward-base-value.json");
    let sample = array![[1.0, 2.0, 3.0]];
    let forward = StencilDifferentiationOptions {
        relative_points: array![0.0, 1.0],
        step_size: StencilStepSize::Fixed(array![1e-3]),
        use_relative_step_size: false,
        ..Default::default()
    };
    // `quadratic` is 16 at (1, 2, 3), so the base row is not evaluated.
    let known = StencilDifferentiationOptions {
        base_value: Some(vec![array![16.0]]),
        ..forward.clone()
    };
    let mut model = quadratic;
    let with = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &known,
        None,
    )
    .unwrap();
    let without = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &forward,
        None,
    )
    .unwrap();
    let expected = &vector["expected"]["with_base_value"];
    assert_close(
        with[0].jacobian.iter().copied(),
        &flat(&expected["values"]),
        1e-12,
        1e-14,
    );
    assert_close(
        without[0].jacobian.iter().copied(),
        &flat(&vector["expected"]["without_base_value"]["values"]),
        1e-12,
        1e-14,
    );
    assert_close(
        with[0].evaluation_points.iter().copied(),
        &flat(&expected["evaluation_points"]),
        1e-15,
        0.0,
    );
    assert_close(
        with[0].function_values.iter().copied(),
        &flat(&expected["function_values"]),
        1e-12,
        1e-14,
    );
    assert_eq!(with[0].evaluations, 3);
    assert_eq!(without[0].evaluations, 4);
    assert!(
        with[0]
            .evaluation_points
            .rows()
            .into_iter()
            .all(|row| row != sample.row(0))
    );
    let plan =
        StencilDifferentiationPlan::new(sample.view(), DerivativeOrder::Jacobian, &known).unwrap();
    assert!(plan.replaces_base_row());
    assert_eq!(plan.evaluation_points().nrows(), 3);
    assert_eq!(plan.sample_layouts()[0].base_row, Some(0));

    let vector = reference("G167-hessian-base-value.json");
    let hessian = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![1e-4]),
        ..Default::default()
    };
    let known = StencilDifferentiationOptions {
        base_value: Some(vec![array![16.0]]),
        ..hessian.clone()
    };
    let with = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Hessian,
        &known,
        None,
    )
    .unwrap();
    let without = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Hessian,
        &hessian,
        None,
    )
    .unwrap();
    let expected = &vector["expected"]["with_base_value"];
    assert_close(
        with[0].hessian.as_ref().unwrap().iter().copied(),
        &flat(&expected["values"]),
        1e-10,
        1e-12,
    );
    assert_close(
        with[0].jacobian.iter().copied(),
        &flat(&expected["gradient_values"]),
        1e-10,
        1e-12,
    );
    assert_eq!(with[0].hessian, without[0].hessian);
    assert_eq!(with[0].jacobian, without[0].jacobian);
    assert_eq!(with[0].evaluations, 18);
    assert_eq!(without[0].evaluations, 19);
}

/// A malformed known base value returns `InvalidInput` before or after the model call, as its contract states.
#[test]
fn base_value_contract_is_checked() {
    let calls = Cell::new(0usize);
    let mut model = |points: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        Ok(vec![
            points
                .sum_axis(ndarray::Axis(1))
                .insert_axis(ndarray::Axis(1)),
        ])
    };
    let forward = |base_value: Vec<Array1<f64>>| StencilDifferentiationOptions {
        relative_points: array![0.0, 1.0],
        base_value: Some(base_value),
        ..Default::default()
    };
    let invalid = |result: Result<Vec<_>>| matches!(result, Err(DesignOptError::InvalidInput(_)));
    let two_samples = array![[0.0, 1.0], [1.0, 2.0]];
    let one_sample = array![[0.0, 1.0]];
    for (samples, options) in [
        (two_samples.view(), forward(vec![array![1.0]])),
        (one_sample.view(), forward(Vec::new())),
        (one_sample.view(), forward(vec![array![f64::NAN]])),
    ] {
        let result = differentiate_stencil(
            samples,
            &mut model,
            DerivativeOrder::Jacobian,
            &options,
            None,
        );
        assert!(invalid(result));
    }
    assert_eq!(calls.get(), 0);
    // A wrong width with the forward and the central gradient (which lists no base row), then more known rows
    // than output groups.
    let central = StencilDifferentiationOptions {
        base_value: Some(vec![array![1.0, 2.0]]),
        ..Default::default()
    };
    for options in [
        forward(vec![array![1.0, 2.0]]),
        central,
        forward(vec![array![1.0], array![2.0]]),
    ] {
        let result = differentiate_stencil(
            one_sample.view(),
            &mut model,
            DerivativeOrder::Jacobian,
            &options,
            None,
        );
        assert!(invalid(result));
    }
}

/// A row budget below the planned rows fails before any model call, and a sufficient budget succeeds.
#[test]
fn max_evaluations_rejects_before_any_model_call() {
    let vector = reference("G167-budget-rejection.json");
    let calls = Cell::new(0usize);
    let mut model = |points: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        Ok(vec![
            points
                .sum_axis(ndarray::Axis(1))
                .insert_axis(ndarray::Axis(1)),
        ])
    };
    let budget = |limit: usize| StencilDifferentiationOptions {
        max_evaluations: Some(limit),
        ..Default::default()
    };
    // The central gradient of two variables needs 4 rows.
    let sample = array![[0.0, 0.0]];
    let rejected = vector["inputs"]["rejected_max_evaluations"]
        .as_u64()
        .unwrap() as usize;
    let result = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &budget(rejected),
        None,
    );
    let Err(DesignOptError::InvalidInput(message)) = result else {
        panic!("the budget must reject the stencil");
    };
    let requested = vector["expected"]["rejected"]["requested_rows"]
        .as_u64()
        .unwrap();
    assert!(message.contains(&format!("needs {requested} evaluation rows")));
    assert!(message.contains("max_evaluations=3"));
    assert_eq!(calls.get(), 0);
    let accepted = vector["inputs"]["accepted_max_evaluations"]
        .as_u64()
        .unwrap() as usize;
    let result = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &budget(accepted),
        None,
    )
    .unwrap();
    assert_close(
        result[0].jacobian.iter().copied(),
        &flat(&vector["expected"]["accepted"]["values"]),
        1e-12,
        0.0,
    );
    assert_eq!(result[0].evaluations, 4);
    assert_eq!(calls.get(), 1);
    let empty = Array2::<f64>::zeros((0, 2));
    let result = differentiate_stencil(
        empty.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &budget(0),
        None,
    )
    .unwrap();
    assert_eq!(result[0].evaluations, 0);
    assert_eq!(calls.get(), 2);
}

/// Count each adapter call and record its row count, then pass the rows to the model.
struct CountingAdapter {
    rows: Vec<usize>,
}

impl StencilEvaluationAdapter for CountingAdapter {
    /// Record the row count of this call and forward the rows unchanged.
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>> {
        self.rows.push(samples.nrows());
        model.evaluate(samples)
    }
}

/// A row cap per call splits the rows into adapter calls, keeps the derivative bits, and rejects unstable outputs.
#[test]
fn evaluation_batch_size_splits_calls_and_keeps_values() {
    let vector = reference("G167-gradient-evaluation-batches.json");
    let sample = array![[0.5, -1.5]];
    let mut model = |points: ArrayView2<'_, f64>| {
        Ok(vec![
            Array2::from_shape_fn((points.nrows(), 1), |(row, _)| {
                points[(row, 0)] * points[(row, 1)]
            }),
            Array2::from_shape_fn((points.nrows(), 1), |(row, _)| {
                points[(row, 0)] - points[(row, 1)].powi(2)
            }),
        ])
    };
    let unbatched = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![1e-4]),
        use_relative_step_size: false,
        ..Default::default()
    };
    // The 4 central rows with a cap of 3 give calls of 3 and 1 rows.
    let batched = StencilDifferentiationOptions {
        evaluation_batch_size: Some(3),
        ..unbatched.clone()
    };
    let mut adapter = CountingAdapter { rows: Vec::new() };
    let split = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &batched,
        Some(&mut adapter),
    )
    .unwrap();
    let whole = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &unbatched,
        None,
    )
    .unwrap();
    let expected_rows: Vec<usize> = vector["expected"]["call_row_counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|count| count.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(adapter.rows, expected_rows);
    for (group, expected) in vector["expected"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(split[group].jacobian, whole[group].jacobian);
        assert_eq!(
            split[group].evaluation_points,
            whole[group].evaluation_points
        );
        assert_close(
            split[group].jacobian.iter().copied(),
            &flat(expected),
            1e-12,
            0.0,
        );
        assert_eq!(split[group].evaluations, 4);
    }
    let mut calls = 0usize;
    let mut unstable = |points: ArrayView2<'_, f64>| {
        calls += 1;
        Ok(vec![Array2::zeros((points.nrows(), calls))])
    };
    let result = differentiate_stencil(
        sample.view(),
        &mut unstable,
        DerivativeOrder::Jacobian,
        &batched,
        None,
    );
    assert!(matches!(result, Err(DesignOptError::Evaluation(_))));
}

/// `from_group_values` inserts the known row of its own group when the plan replaced the base row.
#[test]
fn from_group_values_inserts_the_known_row_of_its_group() {
    let options = StencilDifferentiationOptions {
        relative_points: array![0.0, 1.0],
        step_size: StencilStepSize::Fixed(array![1e-3]),
        use_relative_step_size: false,
        // The values of x0 + x1 and 3 x0 - x1 at (1, 2).
        base_value: Some(vec![array![3.0], array![1.0]]),
        ..Default::default()
    };
    let plan = StencilDifferentiationPlan::new(
        array![[1.0, 2.0]].view(),
        DerivativeOrder::Jacobian,
        &options,
    )
    .unwrap();
    assert!(plan.replaces_base_row());
    let points = plan.evaluation_points();
    assert_eq!(points.nrows(), 2);
    let first = points
        .map_axis(ndarray::Axis(1), |x| x[0] + x[1])
        .insert_axis(ndarray::Axis(1));
    let second = points
        .map_axis(ndarray::Axis(1), |x| 3.0 * x[0] - x[1])
        .insert_axis(ndarray::Axis(1));
    let first = plan.from_group_values(0, first.view()).unwrap();
    let second = plan.from_group_values(1, second.view()).unwrap();
    assert_close(first.jacobian.iter().copied(), &[1.0, 1.0], 0.0, 1e-9);
    assert_close(second.jacobian.iter().copied(), &[3.0, -1.0], 0.0, 1e-9);
    assert_eq!(first.evaluations, 2);
    assert!(first.batch_metadata.is_empty());
    let values = Array2::zeros((2, 1));
    assert!(matches!(
        plan.from_function_values(values.view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    // Without base_value there is no row to select, so a group index is rejected.
    let unknown = StencilDifferentiationPlan::new(
        array![[1.0, 2.0]].view(),
        DerivativeOrder::Jacobian,
        &StencilDifferentiationOptions {
            base_value: None,
            ..options
        },
    )
    .unwrap();
    let values = Array2::zeros((unknown.evaluation_points().nrows(), 1));
    assert!(matches!(
        unknown.from_group_values(0, values.view()),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(unknown.from_function_values(values.view()).is_ok());
}

/// Return the model values with the metadata `{"call": "<index>"}` of each call.
struct MetadataAdapter {
    calls: usize,
}

impl StencilEvaluationAdapter for MetadataAdapter {
    /// Forward the rows without metadata.
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>> {
        model.evaluate(samples)
    }

    /// Forward the rows and attach the index of this call as metadata.
    fn evaluate_with_metadata(
        &mut self,
        model: &mut dyn StencilFunction,
        samples: ArrayView2<'_, f64>,
    ) -> Result<FunctionEvaluation> {
        let values = model.evaluate(samples)?;
        let metadata = BTreeMap::from([("call".to_string(), self.calls.to_string())]);
        self.calls += 1;
        Ok(FunctionEvaluation { values, metadata })
    }
}

/// The result keeps one metadata map per adapter call, in call order, only with the retained trace.
#[test]
fn adapter_metadata_is_kept_once_per_call() {
    let vector = reference("G185-adapter-batch-metadata.json");
    let sample = array![[2.0, 4.0]];
    let mut model = |points: ArrayView2<'_, f64>| {
        Ok(vec![Array2::from_shape_fn(
            (points.nrows(), 1),
            |(row, _)| points[(row, 0)].powi(2) + 3.0 * points[(row, 1)],
        )])
    };
    let options = StencilDifferentiationOptions {
        step_size: StencilStepSize::Fixed(array![1e-3]),
        use_relative_step_size: false,
        evaluation_batch_size: Some(2),
        ..Default::default()
    };
    let mut adapter = MetadataAdapter { calls: 0 };
    let result = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &options,
        Some(&mut adapter),
    )
    .unwrap();
    assert_close(
        result[0].jacobian.iter().copied(),
        &flat(&vector["expected"]["values"]),
        0.0,
        1e-9,
    );
    let expected: Vec<BTreeMap<String, String>> =
        serde_json::from_value(vector["expected"]["batch_metadata"].clone()).unwrap();
    assert_eq!(result[0].batch_metadata, expected);
    assert_eq!(result[0].evaluations, 4);
    let untraced = StencilDifferentiationOptions {
        retain_evaluation_trace: false,
        ..options.clone()
    };
    let result = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &untraced,
        Some(&mut MetadataAdapter { calls: 0 }),
    )
    .unwrap();
    assert!(result[0].batch_metadata.is_empty());
    let plain = StencilDifferentiationOptions {
        evaluation_batch_size: None,
        ..options
    };
    let result = differentiate_stencil(
        sample.view(),
        &mut model,
        DerivativeOrder::Jacobian,
        &plain,
        None,
    )
    .unwrap();
    assert_eq!(result[0].batch_metadata, vec![BTreeMap::new()]);
}

/// The evaluation count stays exact when the trace is not retained.
#[test]
fn evaluation_count_survives_without_the_trace() {
    let vector = reference("G186-hessian-evaluation-count.json");
    let mut model = |points: ArrayView2<'_, f64>| {
        Ok(vec![Array2::from_shape_fn(
            (points.nrows(), 1),
            |(row, _)| points[(row, 0)].powi(2) * points[(row, 1)],
        )])
    };
    let options = StencilDifferentiationOptions {
        retain_evaluation_trace: false,
        ..Default::default()
    };
    let result = differentiate_stencil(
        array![[1.0, 2.0]].view(),
        &mut model,
        DerivativeOrder::Hessian,
        &options,
        None,
    )
    .unwrap();
    // The default Hessian of two variables evaluates 9 rows: base 1, axial 4, and corners 4.
    let expected = &vector["expected"];
    assert_eq!(
        result[0].evaluations as u64,
        expected["evaluations"].as_u64().unwrap()
    );
    let shape = |value: &Value| -> Vec<usize> {
        flat(value).into_iter().map(|size| size as usize).collect()
    };
    assert_eq!(
        result[0].evaluation_points.shape(),
        shape(&expected["evaluation_points_shape"]).as_slice()
    );
    assert_eq!(
        result[0].function_values.shape(),
        shape(&expected["function_values_shape"]).as_slice()
    );
}
