//! Core behavior qualification candidates. Root runs these after applying all family sources.

use designopt_bridge::{
    BridgeResult, CallScope, CallbackCell, ErrorKind, HostCallback, HostFailure, Registry, Value,
};
use std::{cell::Cell, rc::Rc};

/// Build the public positional/keyword envelope without relying on a language wrapper.
fn args(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(keywords.into_iter().map(|(k, v)| (k.into(), v)).collect()),
        ),
    ])
}

/// Build a copied row-major real array of the declared shape.
fn array(shape: &[usize], data: &[f64]) -> Value {
    Value::RealArray {
        shape: shape.to_vec(),
        data: data.to_vec(),
    }
}

/// Read a required result field while retaining typed values.
fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.field(name).expect("record").expect("field")
}

/// Batch volumes retain the scalar native kernel, fixed coordinates, and empty shape behavior.
#[test]
fn box_volume_rows_preserve_scalar_results_and_strict_controls() -> BridgeResult<()> {
    let registry = Registry::standard();
    let lower = array(&[2, 2], &[0.0, 2.0, 1.0, 3.0]);
    let upper = array(&[2, 2], &[2.0, 4.0, 1.0, 5.0]);
    let result = registry
        .call("box_volumes", &args(vec![lower, upper], vec![]))?
        .value;
    let (shape, values) = result.as_real_array()?;
    assert_eq!(shape, &[2]);
    assert_eq!(values, &[4.0, 0.0]);
    let error = registry
        .call(
            "box_volumes",
            &args(
                vec![
                    array(&[1, 1], &[0.0]),
                    array(&[1, 1], &[1.0]),
                    Value::Bool(true),
                ],
                vec![],
            ),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Type);
    let bounds = registry
        .new_object(
            "DesignBox",
            &args(vec![array(&[1], &[0.0]), array(&[1], &[1.0])], vec![]),
        )?
        .object;
    let error = registry
        .call(
            "sample_box",
            &args(vec![Value::Object(bounds), Value::Real(1.5)], vec![]),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Type);
    Ok(())
}

/// Prepared conversion preserves inactive infinity signals and rejects unknown policy fields.
#[test]
fn prepared_conversion_keeps_unavailable_and_inactive_signals() -> BridgeResult<()> {
    let registry = Registry::standard();
    let policy = Value::Record(vec![
        ("lower_limit".into(), Value::Real(f64::NAN)),
        ("upper_limit".into(), Value::Real(f64::NAN)),
    ]);
    let prepared = registry
        .new_object("PreparedDeficitConversion", &args(vec![policy], vec![]))?
        .object;
    let output = registry
        .call_method(
            &prepared,
            "convert",
            &args(vec![array(&[2, 1], &[1.0, f64::INFINITY])], vec![]),
        )?
        .value;
    let entries = output.as_list()?;
    assert!(
        entries[0]
            .as_real_array()?
            .1
            .iter()
            .all(|v| *v == f64::NEG_INFINITY)
    );
    let evaluation = registry
        .new_object("DesignEvaluation", &args(vec![entries[0].clone()], vec![]))?
        .object;
    let physical = registry
        .call_method(
            &evaluation,
            "physical_feasibility_deficit",
            &Value::Record(vec![]),
        )?
        .value;
    assert_eq!(physical.as_real_array()?.0, &[2, 0]);
    let unknown = Value::Record(vec![("retired_policy".into(), Value::Bool(true))]);
    let error = registry
        .new_object("PreparedDeficitConversion", &args(vec![unknown], vec![]))
        .unwrap_err();
    assert_eq!(
        error.message,
        "unknown deficit conversion option: retired_policy"
    );
    Ok(())
}

struct Failing {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for Failing {
    /// Fail with the original model message and count actual host invocations.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        Err(HostFailure::new("original core failure"))
    }
}
struct Twice;
impl HostCallback for Twice {
    /// Request the native model twice. The first failure must suppress the second host invocation.
    fn call(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let points = &args.as_list().map_err(|e| HostFailure::new(e.message))?[1];
        assert!(scope.request("model", points).is_err());
        assert!(scope.request("model", points).is_err());
        Err(HostFailure::new("secondary adapter failure"))
    }
}

/// Scoped adapters retain the first model failure even when an adapter catches it and fails later.
#[test]
fn stencil_scope_keeps_first_failure_and_actual_host_call_count() -> BridgeResult<()> {
    let calls = Rc::new(Cell::new(0));
    let model = Value::Callback(CallbackCell::new(Failing {
        calls: calls.clone(),
    }));
    let adapter = Value::Callback(CallbackCell::new(Twice));
    let error = Registry::standard()
        .call(
            "differentiate_stencil",
            &args(
                vec![array(&[1, 1], &[1.0]), model],
                vec![("adapter", adapter)],
            ),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "original core failure");
    assert_eq!(calls.get(), 1);
    Ok(())
}

/// Zero derivative budgets return a truthful native partial result without invoking the model.
#[test]
fn differentiation_budget_preserves_native_termination_and_empty_axes() -> BridgeResult<()> {
    let calls = Rc::new(Cell::new(0));
    let model = Value::Callback(CallbackCell::new(Failing {
        calls: calls.clone(),
    }));
    let options = Value::Record(vec![
        ("max_evaluations".into(), Value::UInt(0)),
        ("retain_diagnostics".into(), Value::Bool(true)),
    ]);
    let result = Registry::standard()
        .call(
            "differentiate",
            &args(
                vec![array(&[1, 1], &[1.0]), model],
                vec![("options", options)],
            ),
        )?
        .value;
    assert_eq!(
        field(&result, "termination").as_text()?,
        "evaluation-budget-exhausted"
    );
    assert_eq!(field(&result, "evaluations").as_uint()?, 0);
    assert_eq!(field(&result, "jacobian").as_real_array()?.0, &[0, 0, 1]);
    assert!(!matches!(field(&result, "diagnostics"), Value::None));
    assert_eq!(calls.get(), 0);
    Ok(())
}

struct Reenter {
    object: Rc<std::cell::RefCell<Option<designopt_bridge::ObjectRef>>>,
    busy: Rc<Cell<bool>>,
}
impl HostCallback for Reenter {
    /// Reenter a locked evaluator and then return a valid one-row physical response.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let registry = Registry::standard();
        let object = self
            .object
            .borrow()
            .as_ref()
            .expect("installed evaluator")
            .clone();
        let error = registry
            .call_method(&object, "diagnostics", &Value::Record(vec![]))
            .unwrap_err();
        self.busy.set(error.kind == ErrorKind::Busy);
        registry
            .new_object(
                "MappingResponse",
                &args(vec![array(&[1, 1], &[-1.0])], vec![]),
            )
            .map(|out| Value::Object(out.object))
            .map_err(|e| HostFailure::new(e.message))
    }
}

/// Evaluators retain their native object lock during callbacks. Reentry fails without blocking or corrupting the outer call.
#[test]
fn mapping_reentry_reports_busy_and_preserves_the_outer_result() -> BridgeResult<()> {
    let registry = Registry::standard();
    let object = Rc::new(std::cell::RefCell::new(None));
    let busy = Rc::new(Cell::new(false));
    let host = Value::Callback(CallbackCell::new(Reenter {
        object: object.clone(),
        busy: busy.clone(),
    }));
    let evaluator = registry
        .new_object("MappedDesignEvaluator", &args(vec![host], vec![]))?
        .object;
    *object.borrow_mut() = Some(evaluator.clone());
    let result = registry.call_method(
        &evaluator,
        "__call__",
        &args(vec![array(&[1, 1], &[0.0])], vec![]),
    );
    object.borrow_mut().take();
    let result = result?.value;
    assert_eq!(result.as_object()?.class(), "DesignEvaluation");
    assert!(busy.get());
    Ok(())
}

/// Return dy/dt = -y with output y, as an OdeEvaluation object or as a plain record.
struct Decay {
    record: bool,
}
impl HostCallback for Decay {
    /// Build the reply for the state argument in the selected form.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, state) = args.as_list().unwrap()[0].as_real_array().unwrap();
        let derivative = array(&[1], &[-state[0]]);
        let output = array(&[1], &[state[0]]);
        if self.record {
            return Ok(Value::Record(vec![
                ("derivative".into(), derivative),
                ("output".into(), output),
            ]));
        }
        Registry::standard()
            .new_object("OdeEvaluation", &args_of(vec![derivative, output]))
            .map(|made| Value::Object(made.object))
            .map_err(|error| HostFailure::new(error.message))
    }
}
/// Build a positional-only argument envelope.
fn args_of(positional: Vec<Value>) -> Value {
    args(positional, vec![])
}

/// Protect the plain ODE reply form: a record reply gives the same states and outputs as the object reply.
#[test]
fn record_ode_replies_match_object_replies() -> BridgeResult<()> {
    let registry = Registry::standard();
    let run = |record: bool| {
        registry.call(
            "integrate_ode_runge_kutta_with_outputs",
            &args(
                vec![
                    Value::Callback(CallbackCell::new(Decay { record })),
                    array(&[3], &[0.0, 0.5, 1.0]),
                    array(&[1], &[1.0]),
                ],
                vec![],
            ),
        )
    };
    let object = run(false)?.value;
    let plain = run(true)?.value;
    for name in ["states", "outputs", "evaluations", "output_evaluations"] {
        assert_eq!(
            format!("{:?}", field(&object, name)),
            format!("{:?}", field(&plain, name))
        );
    }
    Ok(())
}
