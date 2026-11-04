//! Caller factories receive validated support values and retain mutable model, factory, and curve behavior.

use designopt_core::{
    BottomUpMapping, ContinuousVariableMapping, DesignOptError, FunctionalCurve,
    FunctionalVariable, MappingResponse, Result,
};
use ndarray::{Array2, ArrayView1, ArrayViewD, IxDyn, array};

/// A mutable custom factory sees sorted fixed/free supports and its curves reach the mutable system model without native substitution.
#[test]
fn caller_factory_controls_curves_and_reuses_validated_fixed_supports() {
    let mut factory_calls = 0;
    let mut model_calls = 0;
    let factory = |locations: ArrayView1<'_, f64>,
                   values: ArrayView1<'_, f64>|
     -> Result<FunctionalCurve<'static>> {
        factory_calls += 1;
        assert_eq!(locations, array![0.0, 0.5, 1.0].view());
        assert_eq!(values[1], 3.0);
        let average = values.sum() / values.len() as f64;
        let mut curve_calls = 0;
        Ok(Box::new(move |queries: ArrayViewD<'_, f64>| {
            curve_calls += 1;
            Ok(queries.mapv(|query| query + average + curve_calls as f64))
        }))
    };
    let model = |rows: &mut [Vec<FunctionalCurve<'static>>]| {
        model_calls += 1;
        let mut responses = Array2::zeros((rows.len(), 1));
        let query = ndarray::ArrayD::from_elem(IxDyn(&[]), 0.25);
        for (row, functions) in rows.iter_mut().enumerate() {
            responses[(row, 0)] = functions[0](query.view())?[IxDyn(&[])];
        }
        MappingResponse::new(responses, Array2::zeros((rows.len(), 0)))
    };
    let variable =
        FunctionalVariable::new(array![0.0, 0.5, 1.0], array![0.5], array![3.0]).unwrap();
    let native = ContinuousVariableMapping::new(model, vec![variable]).unwrap();
    let mut custom = native.with_interpolator_factory(factory).unwrap();
    let response = custom.map(array![[1.0, 5.0], [2.0, 7.0]].view()).unwrap();
    assert_eq!(response.performance_measure(), &array![[4.25], [5.25]]);
    drop(custom);
    assert_eq!(factory_calls, 2);
    assert_eq!(model_calls, 1);
}

/// Factory failures remain typed failures, and empty design batches do not construct unused curves.
#[test]
fn custom_factory_errors_propagate_and_empty_batches_preserve_output_rows() {
    let variable = FunctionalVariable::new(array![0.0], array![], array![]).unwrap();
    let factory =
        |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| -> Result<FunctionalCurve<'static>> {
            Err(DesignOptError::Evaluation(
                "custom interpolation failed".into(),
            ))
        };
    let model = |rows: &mut [Vec<FunctionalCurve<'static>>]| {
        MappingResponse::new(
            Array2::zeros((rows.len(), 1)),
            Array2::zeros((rows.len(), 0)),
        )
    };
    let mut custom = ContinuousVariableMapping::new(model, vec![variable])
        .unwrap()
        .with_interpolator_factory(factory)
        .unwrap();
    assert!(
        matches!(custom.map(array![[1.0]].view()),Err(DesignOptError::Evaluation(message)) if message=="custom interpolation failed")
    );
    let empty = custom.map(Array2::zeros((0, 1)).view()).unwrap();
    assert_eq!(empty.performance_measure().dim(), (0, 1));
}
