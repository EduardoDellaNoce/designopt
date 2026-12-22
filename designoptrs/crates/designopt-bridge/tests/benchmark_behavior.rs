//! Test the native benchmark handles and array shapes through the operation registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{BridgeResult, Registry, Value};

fn args(values: Vec<Value>) -> Value {
    Value::Record(vec![("positional".into(), Value::List(values))])
}

fn vector(values: Vec<f64>) -> Value {
    Value::RealArray {
        shape: vec![values.len()],
        data: values,
    }
}

/// Benchmark records hold working model callbacks and a solver-compatible coefficient object.
#[test]
fn factory_problems_can_be_evaluated_at_their_reference_designs() -> BridgeResult<()> {
    let registry = Registry::standard();
    let result = registry
        .call("more_garbow_hillstrom", &args(vec![Value::UInt(1)]))?
        .value;
    let problem = result.field("problem")?.unwrap().as_object()?;
    let design = result.field("design")?.unwrap().clone();
    let residual = registry
        .call_method(problem, "residual", &args(vec![design]))?
        .value;
    assert_eq!(residual.as_real_array()?.1, [0.0, 0.0]);

    let result = registry
        .call("hock_schittkowski", &args(vec![Value::UInt(12)]))?
        .value;
    let problem = result.field("problem")?.unwrap().as_object()?;
    let design = args(vec![result.field("design")?.unwrap().clone()]);
    let cost = registry.call_method(problem, "objective", &design)?.value;
    assert_eq!(cost.as_real()?, -30.0);
    let constraints = registry
        .call_method(problem, "evaluate_constraints", &design)?
        .value;
    assert_eq!(constraints.as_object()?.class(), "ConstraintResiduals");
    let values = registry
        .call_method(constraints.as_object()?, "inequality", &args(vec![]))?
        .value;
    assert_eq!(values.as_real_array()?.1, [0.0]);

    let result = registry
        .call("maros_meszaros", &args(vec![Value::Text("HS21".into())]))?
        .value;
    let program = result.field("problem")?.unwrap().as_object()?;
    assert_eq!(program.class(), "QuadraticProgram");
    assert_eq!(
        registry
            .call_method(program, "constant", &args(vec![]))?
            .value
            .as_real()?,
        -100.0
    );
    Ok(())
}

/// Matrix operations retain row order and reject the gaps of disconnected fronts.
#[test]
fn fronts_accept_design_rows_and_reject_invalid_parameters() -> BridgeResult<()> {
    let registry = Registry::standard();
    let rows = Value::RealArray {
        shape: vec![2, 2],
        data: vec![0.0, 0.0, 1.0, 0.0],
    };
    let values = registry.call("zdt", &args(vec![rows]))?.value;
    let (shape, data) = values.as_real_array()?;
    assert_eq!(shape, [2, 2]);
    assert_eq!(data, [0., 1., 1., 0.]);
    let invalid = args(vec![Value::Text("ZDT3".into()), vector(vec![0.1])]);
    assert!(registry.call("pareto_reference_front", &invalid).is_err());
    Ok(())
}
