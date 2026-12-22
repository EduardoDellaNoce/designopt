//! Behavior of the core operations through the bridge: volumes, conversions, derivatives, and callbacks.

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

/// The bridge keeps the selected sequence, start index and seeded scrambling.
#[test]
fn low_discrepancy_blocks_keep_their_order_and_scramble() -> BridgeResult<()> {
    let registry = Registry::standard();
    let bounds = registry
        .new_object(
            "DesignBox",
            &args(vec![array(&[1], &[0.0]), array(&[1], &[1.0])], vec![]),
        )?
        .object;
    for (name, expected) in [("halton_sample", 0.25), ("sobol_sample", 0.75)] {
        let block = |start, count, scramble, seed| -> BridgeResult<Value> {
            Ok(registry
                .call(
                    name,
                    &args(
                        vec![Value::Object(bounds.clone()), Value::UInt(count)],
                        vec![
                            ("start_index", Value::UInt(start)),
                            ("scramble", Value::Bool(scramble)),
                            ("seed", Value::UInt(seed)),
                        ],
                    ),
                )?
                .value)
        };
        assert_eq!(block(2, 1, false, 0)?.as_real_array()?.1, &[expected]);
        let whole = block(0, 5, true, 7)?;
        assert_eq!(
            block(2, 3, true, 7)?.as_real_array()?.1,
            &whole.as_real_array()?.1[2..]
        );
        assert_ne!(
            block(0, 5, true, 8)?.as_real_array()?.1,
            whole.as_real_array()?.1
        );
    }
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
    /// Request the native model twice; the first failure must suppress the second host call.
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

/// Reentry into an evaluator during its callback reports Busy and keeps the outer result.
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

/// A record ODE reply gives the same states and outputs as the object reply.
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

/// Linear host model `y = 2 x` on one coordinate that counts its calls and the rows of each call.
struct Linear {
    calls: Rc<Cell<usize>>,
    rows: Rc<std::cell::RefCell<Vec<usize>>>,
}
impl HostCallback for Linear {
    /// Return one response group with `2 x` per row.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let (shape, data) = args.as_list().unwrap()[0].as_real_array().unwrap();
        self.rows.borrow_mut().push(shape[0]);
        let doubled: Vec<f64> = data.iter().map(|value| 2.0 * value).collect();
        Ok(Value::List(vec![array(shape, &doubled)]))
    }
}

/// Stencil options take `use_relative_step_size` and the row controls, and reject `relative_step`.
#[test]
fn stencil_options_take_the_step_flag_and_the_row_controls() -> BridgeResult<()> {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let rows = Rc::new(std::cell::RefCell::new(Vec::new()));
    let model = Value::Callback(CallbackCell::new(Linear {
        calls: calls.clone(),
        rows: rows.clone(),
    }));
    let options = Value::Record(vec![
        ("use_relative_step_size".into(), Value::Bool(false)),
        ("step_size".into(), Value::Real(0.25)),
        ("evaluation_batch_size".into(), Value::UInt(1)),
    ]);
    let groups = registry
        .call(
            "differentiate_stencil",
            &args(
                vec![array(&[1, 1], &[3.0]), model.clone()],
                vec![("options", options)],
            ),
        )?
        .value;
    // One result record per response group.
    let result = &groups.as_list()?[0];
    // An absolute step keeps h = 0.25 at x = 3; a relative step would give 0.75.
    assert_eq!(field(result, "step_sizes").as_real_array()?.1, &[0.25]);
    // The central stencil evaluates its two offset rows, one row per call under the cap.
    assert_eq!(field(result, "evaluations").as_uint()?, 2);
    assert_eq!(*rows.borrow(), vec![1, 1]);
    assert_eq!(calls.get(), 2);
    let capped = registry.call(
        "differentiate_stencil",
        &args(
            vec![array(&[1, 1], &[3.0]), model.clone()],
            vec![(
                "options",
                Value::Record(vec![("max_evaluations".into(), Value::UInt(0))]),
            )],
        ),
    );
    assert_eq!(capped.unwrap_err().kind, ErrorKind::InvalidInput);
    let old = registry.call(
        "differentiate_stencil",
        &args(
            vec![array(&[1, 1], &[3.0]), model],
            vec![(
                "options",
                Value::Record(vec![("relative_step".into(), Value::Bool(false))]),
            )],
        ),
    );
    assert_eq!(old.unwrap_err().kind, ErrorKind::InvalidInput);
    Ok(())
}

/// Position conversion keeps the query shape and reports a position outside the subset as None.
#[test]
fn index_base_conversion_reports_unavailable_positions_as_none() -> BridgeResult<()> {
    let mask = Value::BoolArray {
        shape: vec![5],
        data: vec![true, false, true, false, true],
    };
    let query = Value::IndexArray {
        shape: vec![3],
        data: vec![0, 1, 4],
    };
    let result = Registry::standard()
        .call(
            "convert_index_base",
            &args(
                vec![mask, query, Value::Text("full-to-subset".into())],
                vec![],
            ),
        )?
        .value;
    let positions = field(&result, "positions").as_list()?;
    assert_eq!(positions.len(), 3);
    assert_eq!(positions[0].as_uint()?, 0);
    assert!(matches!(positions[1], Value::None));
    assert_eq!(positions[2].as_uint()?, 2);
    assert_eq!(
        field(&result, "mask").as_bool_array()?.1,
        &[true, false, true]
    );
    Ok(())
}

/// Base terms return one record with the `has_nominal`, `has_lower`, and `has_upper` target masks.
#[test]
fn objective_base_terms_return_the_record_with_target_masks() -> BridgeResult<()> {
    let options = Value::Record(vec![
        ("nominal".into(), array(&[2], &[1.0, f64::NAN])),
        ("weights".into(), array(&[2], &[1.0, 1.0])),
    ]);
    let result = Registry::standard()
        .call(
            "objective_base_terms",
            &args(vec![array(&[1, 2], &[2.0, 3.0]), options], vec![]),
        )?
        .value;
    for key in ["raw", "nominal", "lower", "upper"] {
        assert_eq!(field(&result, key).as_real_array()?.0, &[1, 2]);
    }
    assert_eq!(
        field(&result, "has_nominal").as_bool_array()?.1,
        &[true, false]
    );
    assert_eq!(
        field(&result, "has_lower").as_bool_array()?.1,
        &[false, false]
    );
    Ok(())
}

/// Metric names accept another ASCII letter case and reject an inserted space.
#[test]
fn metric_names_match_under_the_choice_name_rule() -> BridgeResult<()> {
    let registry = Registry::standard();
    let first = array(&[1, 2], &[0.0, 0.0]);
    // The rows (0, 0) and (3, 4) have the squared Euclidean distance 25.
    let second = array(&[1, 2], &[3.0, 4.0]);
    let distance = |metric: &str| {
        registry.call(
            "pairwise_distances",
            &args(
                vec![first.clone(), second.clone()],
                vec![("metric", Value::Text(metric.into()))],
            ),
        )
    };
    let canonical = distance("sqeuclidean")?.value;
    // The choice-name rule of `designopt_core::choice_names` maps `SqEuclidean` to `sqeuclidean`.
    let variant = distance("SqEuclidean")?.value;
    assert_eq!(variant.as_real_array()?, canonical.as_real_array()?);
    assert_eq!(canonical.as_real_array()?.1, &[25.0][..]);
    let error = distance("sq euclidean").expect_err("a name with a space names no metric");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    Ok(())
}
