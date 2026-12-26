//! Check that the point bridge preserves interval handles and Hessian guarantees.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Registry, Value};

fn args(positional: Vec<Value>) -> Value {
    Value::Record(vec![("positional".into(), Value::List(positional))])
}

fn field<'a>(record: &'a Value, key: &str) -> &'a Value {
    record.field(key).unwrap().unwrap()
}

/// Reusing an operand must work even when both arguments refer to the same handle.
#[test]
fn interval_operations_preserve_handles_and_guarantees() {
    let registry = Registry::standard();
    let x = registry
        .new_object("Interval", &args(vec![Value::Int(-1), Value::Real(2.)]))
        .unwrap()
        .object;
    let call = |method, inputs| {
        registry
            .call_method(&x, method, &args(inputs))
            .unwrap()
            .value
    };
    let product = call("mul", vec![Value::Object(x.clone())]);
    let lower = registry
        .call_method(product.as_object().unwrap(), "lower", &args(vec![]))
        .unwrap()
        .value;
    assert!(lower.as_real().unwrap() <= -2.);
    let limit = |entry| {
        let rows = Value::List(vec![Value::List(vec![entry])]);
        registry
            .call("hessian_eigenvalue_bounds", &args(vec![rows]))
            .unwrap()
            .value
    };
    let square = limit(call("pow", vec![Value::Int(2)]));
    assert!(field(&square, "bound_rigorous").as_bool().unwrap());
    assert_eq!(field(&square, "lower").as_real().unwrap(), 0.);
    assert!(field(&square, "upper").as_real().unwrap() >= 4.);
    let estimate = limit(call("sin", vec![]));
    assert!(!field(&estimate, "bound_rigorous").as_bool().unwrap());
    let invalid = limit(call("rdiv", vec![Value::Real(1.)]));
    assert_eq!(field(&invalid, "upper").as_real().unwrap(), f64::INFINITY);
    assert!(!field(&invalid, "bound_rigorous").as_bool().unwrap());
    assert!(
        registry
            .call_method(&x, "add", &args(vec![Value::UInt(u64::MAX)]))
            .is_err()
    );
}

struct Quadratic;

impl HostCallback for Quadratic {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, points) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape, &[3, 1]);
        Ok(Value::real_array(vec![3], points.iter().map(|x| x * x).collect()).unwrap())
    }
}

/// A vector response gives one estimated Hessian and never a certificate.
#[test]
fn estimated_bounds_return_one_unverified_range_per_output() {
    let request = args(vec![
        Value::Callback(CallbackCell::new(Quadratic)),
        Value::real_array(vec![1], vec![-1.]).unwrap(),
        Value::real_array(vec![1], vec![1.]).unwrap(),
    ]);
    let limits = Registry::standard()
        .call("estimate_hessian_bounds", &request)
        .unwrap()
        .value;
    let bounds = limits.as_list().unwrap();
    assert_eq!(bounds.len(), 1);
    assert!(!field(&bounds[0], "bound_rigorous").as_bool().unwrap());
    assert!((field(&bounds[0], "lower").as_real().unwrap() - 2.).abs() < 1e-12);
}
