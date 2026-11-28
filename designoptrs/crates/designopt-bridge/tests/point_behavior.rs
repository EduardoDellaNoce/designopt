//! Point bridge behavior contracts. Root runs these only after applying qualified Wave 1 sources.

use designopt_bridge::{
    BridgeError, CallScope, CallbackCell, ErrorKind, HostCallback, HostFailure, Registry, Value,
};
use std::cell::Cell;
use std::rc::Rc;

/// Build the external positional/keyword envelope from copied values.
fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(
                keywords
                    .into_iter()
                    .map(|(name, value)| (name.into(), value))
                    .collect(),
            ),
        ),
    ])
}
/// Build a rank-one owned real input, including an empty vector.
fn vector(data: &[f64]) -> Value {
    Value::RealArray {
        shape: vec![data.len()],
        data: data.to_vec(),
    }
}
/// Read a required test record field without accepting unavailable evidence implicitly.
fn required<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.field(name).unwrap().unwrap()
}
/// Construct a one-dimensional PointBounds object over [-2,2].
fn domain(registry: &Registry) -> Value {
    Value::Object(
        registry
            .new_object(
                "PointBounds",
                &arguments(vec![vector(&[-2.0]), vector(&[2.0])], vec![]),
            )
            .unwrap()
            .object,
    )
}

/// Count scalar observations and return the one-coordinate squared norm, or a supplied host failure.
struct Objective {
    calls: Rc<Cell<usize>>,
    fail: bool,
}
impl HostCallback for Objective {
    /// Accept one real point vector and return its squared norm with exact callback invocation counting.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        if self.fail {
            return Err(HostFailure::new("first point callback failure"));
        }
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::Real(point.iter().map(|value| value * value).sum()))
    }
}

/// Zero objective budget leaves values and feasibility unavailable without invoking the host.
#[test]
fn zero_budget_retains_unavailable_initial_evidence() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let callback = CallbackCell::new(Objective {
        calls: Rc::clone(&calls),
        fail: false,
    });
    let output = registry
        .call(
            "limited_memory_bfgs",
            &arguments(
                vec![Value::Callback(callback), vector(&[1.0]), domain(&registry)],
                vec![(
                    "options",
                    Value::Record(vec![("max_evaluations".into(), Value::UInt(0))]),
                )],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(calls.get(), 0);
    assert!(matches!(required(&output, "feasible"), Value::None));
    assert!(matches!(required(&output, "objective_value"), Value::None));
    assert_eq!(
        required(&output, "status").as_text().unwrap(),
        "max_evaluations"
    );
    assert_eq!(
        required(required(&output, "counts"), "total")
            .as_uint()
            .unwrap(),
        0
    );
    assert!(matches!(
        required(required(&output, "counts"), "analytic_gradient"),
        Value::None
    ));
}

/// Strict options reject Boolean real controls, fractional integer controls, and unknown names before callback work.
#[test]
fn invalid_options_fail_before_objective_work() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let callback = CallbackCell::new(Objective {
        calls: Rc::clone(&calls),
        fail: false,
    });
    for (name, value) in [
        ("gradient_tolerance", Value::Bool(true)),
        ("max_iterations", Value::Real(1.5)),
        ("invented", Value::UInt(1)),
    ] {
        let error = registry
            .call(
                "limited_memory_bfgs",
                &arguments(
                    vec![
                        Value::Callback(callback.clone()),
                        vector(&[1.0]),
                        domain(&registry),
                    ],
                    vec![("options", Value::Record(vec![(name.into(), value)]))],
                ),
            )
            .unwrap_err();
        assert!(matches!(
            error.kind,
            ErrorKind::Type | ErrorKind::InvalidInput
        ));
        if name == "invented" {
            assert_eq!(error.message, "unknown point option: invented");
        }
    }
    assert_eq!(calls.get(), 0);
}

/// Request enough scalar derivative probes to deny one native admission, then return unavailable derivative evidence.
struct ProbingGradient;
impl HostCallback for ProbingGradient {
    /// Use raw rank-one scope inputs. None requires immediate return so native budget termination can proceed.
    fn call(&self, _: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        for point in [0.5, 0.25] {
            let value = scope
                .request("point.objective", &vector(&[point]))
                .map_err(|error| HostFailure::new(error.message))?;
            if matches!(value, Value::None) {
                return Ok(Value::None);
            }
        }
        Ok(vector(&[2.0]))
    }
}

/// Derivative scope probes count actual objective calls and preserve native budget status after denial.
#[test]
fn derivative_probe_denial_preserves_native_budget_termination() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let objective = CallbackCell::new(Objective {
        calls: Rc::clone(&calls),
        fail: false,
    });
    let output = registry
        .call(
            "limited_memory_bfgs",
            &arguments(
                vec![
                    Value::Callback(objective),
                    vector(&[1.0]),
                    domain(&registry),
                ],
                vec![
                    (
                        "options",
                        Value::Record(vec![("max_evaluations".into(), Value::UInt(2))]),
                    ),
                    (
                        "gradient",
                        Value::Callback(CallbackCell::new(ProbingGradient)),
                    ),
                ],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(calls.get(), 2);
    assert_eq!(
        required(&output, "status").as_text().unwrap(),
        "max_evaluations"
    );
    assert_eq!(
        required(required(&output, "counts"), "objective")
            .as_uint()
            .unwrap(),
        2
    );
}

/// A host callback failure retains its first message and never becomes an algorithm success signal.
#[test]
fn first_host_failure_remains_a_callback_error() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let objective = CallbackCell::new(Objective {
        calls: Rc::clone(&calls),
        fail: true,
    });
    let error = registry
        .call(
            "limited_memory_bfgs",
            &arguments(
                vec![
                    Value::Callback(objective),
                    vector(&[1.0]),
                    domain(&registry),
                ],
                vec![],
            ),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "first point callback failure");
    assert_eq!(calls.get(), 1);
}

/// Count the exact combined physical residual invocation, distinct from objective rows.
struct Residual {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for Residual {
    /// Fail if the denied physical residual channel is invoked.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        Err(HostFailure::new("denied residual callback was invoked"))
    }
}

/// Return one constant inequality residual and count each call.
struct ConstantResidual {
    excess: f64,
    calls: Rc<Cell<usize>>,
}
impl HostCallback for ConstantResidual {
    /// Own the native residual record.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let registry = Registry::standard();
        registry
            .new_object(
                "ConstraintResiduals",
                &arguments(vec![vector(&[self.excess])], vec![]),
            )
            .map(|output| Value::Object(output.object))
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// Protect the host default: omitted tolerances accept a residual up to `DEFAULT_CONSTRAINT_TOLERANCE`.
/// Protect against an uncounted row probe: the callback count equals the reported count, and a zero budget makes no call.
#[test]
fn omitted_tolerances_use_the_default_on_every_row() {
    let registry = Registry::standard();
    let run = |excess: f64, keywords: Vec<(&str, Value)>| {
        let calls = Rc::new(Cell::new(0));
        let output = registry
            .call(
                "find_feasible_start",
                &arguments(
                    vec![
                        Value::Callback(CallbackCell::new(ConstantResidual {
                            excess,
                            calls: Rc::clone(&calls),
                        })),
                        vector(&[0.5]),
                        domain(&registry),
                    ],
                    keywords,
                ),
            )
            .unwrap()
            .value;
        let reported = required(required(&output, "counts"), "constraints")
            .as_usize()
            .unwrap();
        assert_eq!(calls.get(), reported);
        (required(&output, "feasible").clone(), calls.get())
    };
    let (feasible, calls) = run(5e-7, vec![]);
    assert!(matches!(feasible, Value::Bool(true)));
    assert!(calls >= 1);
    let (feasible, _) = run(5e-6, vec![]);
    assert!(!matches!(feasible, Value::Bool(true)));
    let budget = Value::Record(vec![("max_evaluations".into(), Value::UInt(0))]);
    let (_, calls) = run(5e-7, vec![("options", budget)]);
    assert_eq!(calls, 0);
}

/// Return one constant inequality residual as a plain list or record.
struct PlainResidual {
    record: bool,
}
impl HostCallback for PlainResidual {
    /// Reply without the nested ConstraintResiduals constructor call.
    fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let inequality = vector(&[0.5]);
        Ok(if self.record {
            Value::Record(vec![("inequality".into(), inequality)])
        } else {
            Value::List(vec![inequality, Value::None])
        })
    }
}

/// Protect the plain reply forms: a list or record reply gives the same result as the object reply,
/// and a list without two families fails with a named error.
#[test]
fn plain_residual_replies_match_the_object_reply() {
    let registry = Registry::standard();
    let run = |callback: Value| {
        registry.call(
            "find_feasible_start",
            &arguments(vec![callback, vector(&[1.5]), domain(&registry)], vec![]),
        )
    };
    let object = run(Value::Callback(CallbackCell::new(ConstantResidual {
        excess: 0.5,
        calls: Rc::new(Cell::new(0)),
    })))
    .unwrap()
    .value;
    for record in [false, true] {
        let plain = run(Value::Callback(CallbackCell::new(PlainResidual { record })))
            .unwrap()
            .value;
        for name in ["feasible", "point", "status"] {
            assert_eq!(
                format!("{:?}", required(&plain, name)),
                format!("{:?}", required(&object, name))
            );
        }
    }
    struct ShortList;
    impl HostCallback for ShortList {
        /// Reply with one family only.
        fn call(&self, _: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
            Ok(Value::List(vec![vector(&[0.0])]))
        }
    }
    let error = run(Value::Callback(CallbackCell::new(ShortList))).unwrap_err();
    assert!(
        error.message.contains("[inequality, equality]"),
        "{}",
        error.message
    );
}

/// Protect the option rule: controls of an inner solver need a named solver.
#[test]
fn inner_options_need_a_named_inner_solver() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let options = Value::Record(vec![(
        "common".into(),
        Value::Record(vec![(
            "inner_options".into(),
            Value::Record(vec![("seed".into(), Value::UInt(3))]),
        )]),
    )]);
    let error = registry
        .call(
            "optimize_constrained",
            &arguments(
                vec![
                    Value::Text("penalty".into()),
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::clone(&calls),
                        fail: false,
                    })),
                    Value::Callback(CallbackCell::new(Residual {
                        calls: Rc::clone(&calls),
                    })),
                    vector(&[1.0]),
                    domain(&registry),
                ],
                vec![
                    ("inequality_tolerances", vector(&[0.0])),
                    ("options", options),
                ],
            ),
        )
        .expect_err("inner options without a solver");
    assert_eq!(error.message, "inner_options needs a named inner_solver");
    assert_eq!(calls.get(), 0);
}

/// A later residual denial preserves the admitted objective row and leaves physical qualification unavailable.
#[test]
fn constrained_poll_preserves_partial_objective_admission() {
    let registry = Registry::standard();
    let objective_calls = Rc::new(Cell::new(0));
    let residual_calls = Rc::new(Cell::new(0));
    let box_object = registry
        .new_object(
            "DesignBox",
            &arguments(vec![vector(&[-2.0]), vector(&[2.0])], vec![]),
        )
        .unwrap()
        .object;
    let output = registry
        .call(
            "pattern_search_with_constraints",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::clone(&objective_calls),
                        fail: false,
                    })),
                    vector(&[1.0]),
                    Value::Object(box_object),
                    Value::Callback(CallbackCell::new(Residual {
                        calls: Rc::clone(&residual_calls),
                    })),
                ],
                vec![
                    // Tolerance length declares one residual before any callback runs.
                    ("inequality_tolerances", vector(&[0.0])),
                    (
                        "options",
                        Value::Record(vec![(
                            "search".into(),
                            Value::Record(vec![("max_evaluations".into(), Value::UInt(1))]),
                        )]),
                    ),
                ],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(objective_calls.get(), 1);
    assert_eq!(residual_calls.get(), 0);
    assert!(matches!(required(&output, "feasible"), Value::None));
    let counts = required(&output, "counts");
    assert_eq!(required(counts, "objective").as_uint().unwrap(), 1);
    assert_eq!(required(counts, "constraints").as_uint().unwrap(), 0);
    assert_eq!(required(counts, "total").as_uint().unwrap(), 1);
}

/// Use the exact native four-argument MMA protocol and return unavailable custom solver success.
struct MmaSolver;
impl HostCallback for MmaSolver {
    /// Exercise both owned native callbacks at the supplied variables and preserve success=None.
    fn call(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let args = args.as_list().unwrap();
        assert_eq!(args.len(), 4);
        let native_args = Value::List(vec![args[1].clone()]);
        for index in [0, 3] {
            let request = Value::Record(vec![
                ("callback".into(), args[index].clone()),
                ("arguments".into(), native_args.clone()),
            ]);
            scope
                .request("bridge.callback", &request)
                .map_err(|error| HostFailure::new(error.message))?;
        }
        Ok(Value::List(vec![args[1].clone(), Value::None]))
    }
}

/// Unknown custom MMA success and unavailable KKT diagnostics never become zero or true.
#[test]
fn mma_custom_solver_preserves_unknown_success_and_diagnostics() {
    let registry = Registry::standard();
    let box_object = registry
        .new_object(
            "DesignBox",
            &arguments(vec![vector(&[-1.0]), vector(&[1.0])], vec![]),
        )
        .unwrap()
        .object;
    let matrix = Value::RealArray {
        shape: vec![1, 1],
        data: vec![1.0],
    };
    let problem = registry
        .new_object(
            "MmaSubproblem",
            &arguments(
                vec![
                    vector(&[0.0]),
                    matrix.clone(),
                    matrix,
                    vector(&[0.0]),
                    vector(&[-2.0]),
                    vector(&[2.0]),
                    Value::Object(box_object),
                ],
                vec![],
            ),
        )
        .unwrap()
        .object;
    let output = registry
        .call(
            "mma_subproblem",
            &arguments(
                vec![Value::Object(problem)],
                vec![("solver", Value::Callback(CallbackCell::new(MmaSolver)))],
            ),
        )
        .unwrap()
        .value;
    for key in [
        "success",
        "iterations",
        "residual_norm",
        "barrier_parameter",
        "multipliers",
    ] {
        assert!(matches!(required(&output, key), Value::None));
    }
    let error = registry
        .new_object("MmaSubproblemContext", &arguments(vec![], vec![]))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
}

/// Return the row sums of squares of one design matrix, and record each received row count.
struct RowObjective {
    rows: Rc<std::cell::RefCell<Vec<usize>>>,
}
impl HostCallback for RowObjective {
    /// Accept one real matrix with one design per row and return one squared norm per row.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, data) = args.as_list().unwrap()[0].as_real_array().unwrap();
        assert_eq!(shape.len(), 2, "a vectorized objective receives a matrix");
        self.rows.borrow_mut().push(shape[0]);
        let values: Vec<f64> = data
            .chunks(shape[1])
            .map(|row| row.iter().map(|value| value * value).sum())
            .collect();
        Ok(vector(&values))
    }
}

/// A vectorized objective receives one matrix per generation and gives the scalar search result.
///
/// Protects the `vectorized` switch of `optimize_population`: one host call per complete batch,
/// one counted objective batch per call, and the same designs and values as the scalar host.
#[test]
fn vectorized_population_objective_receives_one_matrix_per_generation() {
    let registry = Registry::standard();
    let box_object = || {
        Value::Object(
            registry
                .new_object(
                    "DesignBox",
                    &arguments(vec![vector(&[-2.0, -2.0]), vector(&[2.0, 2.0])], vec![]),
                )
                .unwrap()
                .object,
        )
    };
    let options = Value::Record(vec![(
        "population".into(),
        Value::Record(vec![
            ("population_size".into(), Value::UInt(8)),
            ("max_iterations".into(), Value::UInt(3)),
        ]),
    )]);
    let run = |callback: Value, vectorized: bool| {
        registry
            .call(
                "optimize_population",
                &arguments(
                    vec![Value::Text("particle-swarm".into()), callback, box_object()],
                    vec![
                        ("seed", Value::UInt(7)),
                        ("options", options.clone()),
                        ("vectorized", Value::Bool(vectorized)),
                    ],
                ),
            )
            .unwrap()
            .value
    };
    let scalar_calls = Rc::new(Cell::new(0));
    let scalar = run(
        Value::Callback(CallbackCell::new(Objective {
            calls: Rc::clone(&scalar_calls),
            fail: false,
        })),
        false,
    );
    let rows = Rc::new(std::cell::RefCell::new(Vec::new()));
    let batched = run(
        Value::Callback(CallbackCell::new(RowObjective {
            rows: Rc::clone(&rows),
        })),
        true,
    );
    // Initialization and three generations, each with all eight particles.
    assert_eq!(*rows.borrow(), vec![8, 8, 8, 8]);
    assert_eq!(scalar_calls.get(), 32);
    assert_eq!(
        required(&scalar, "point").as_real_array().unwrap(),
        required(&batched, "point").as_real_array().unwrap()
    );
    assert_eq!(
        required(&scalar, "objective_value").as_real().unwrap(),
        required(&batched, "objective_value").as_real().unwrap()
    );
    let counts = required(&batched, "counts");
    assert_eq!(required(counts, "objective").as_uint().unwrap(), 32);
    assert_eq!(required(counts, "objective_batches").as_uint().unwrap(), 4);
}

/// Record each convergence-callback argument list and ask the solver to stop.
struct StopRecorder {
    seen: Rc<std::cell::RefCell<Vec<Value>>>,
}
impl HostCallback for StopRecorder {
    /// Keep the copied arguments and return a Boolean stop request.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.seen.borrow_mut().push(args);
        Ok(Value::Bool(true))
    }
}

/// Host convergence callbacks of the gradient methods receive one state record with both designs.
///
/// Regression: the bridge passes the older `(previous, next, iteration)` scalars again, so a host rule
/// cannot test the design displacement that the native `ConvergenceState` provides.
#[test]
fn convergence_callback_receives_one_state_record_with_both_designs() {
    let registry = Registry::standard();
    let seen = Rc::new(std::cell::RefCell::new(Vec::new()));
    let objective = CallbackCell::new(Objective {
        calls: Rc::new(Cell::new(0)),
        fail: false,
    });
    registry
        .call(
            "optimize_gradient",
            &arguments(
                vec![
                    Value::Text("steepest-descent".into()),
                    Value::Callback(objective),
                    vector(&[1.0]),
                    domain(&registry),
                ],
                vec![(
                    "convergence",
                    Value::Callback(CallbackCell::new(StopRecorder { seen: seen.clone() })),
                )],
            ),
        )
        .unwrap();
    let calls = seen.borrow();
    assert!(!calls.is_empty());
    let arguments = calls[0].as_list().unwrap();
    assert_eq!(arguments.len(), 1);
    let state = &arguments[0];
    assert_eq!(required(state, "iteration").as_uint().unwrap(), 1);
    assert_eq!(
        required(state, "starting_point").as_real_array().unwrap().1,
        &[1.0]
    );
    assert_eq!(required(state, "point").as_real_array().unwrap().0, &[1]);
    assert_eq!(
        required(state, "starting_objective_value")
            .as_real()
            .unwrap(),
        1.0
    );
    assert!(required(state, "objective_value").as_real().is_ok());
    assert!(required(state, "tolerance").as_real().is_ok());
    assert!(matches!(required(state, "constraints"), Value::None));
}

/// Residuals `[0.5 - x]` of the constraint `x >= 0.5`, returned in the plain `[inequality, equality]` form.
struct LowerLimit;
impl HostCallback for LowerLimit {
    /// Return one inequality residual and no equality.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::List(vec![vector(&[0.5 - point[0]]), vector(&[])]))
    }
}

/// The gradient operation takes a constraints callback and qualifies its design with the residuals.
///
/// Regression: the bridge drops the `constraints` keyword or the `evaluation` policy key of G071, so C,
/// C++, and Julia callers cannot run the constrained gradient methods, or a policy without constraints is
/// silently ignored.
#[test]
fn gradient_constraints_qualify_the_design_and_need_a_callback_for_a_policy() {
    let registry = Registry::standard();
    let objective = || {
        Value::Callback(CallbackCell::new(Objective {
            calls: Rc::new(Cell::new(0)),
            fail: false,
        }))
    };
    let positional = |registry: &Registry| {
        vec![
            Value::Text("quasi-newton".into()),
            objective(),
            vector(&[1.0]),
            domain(registry),
        ]
    };
    let policy = Value::Record(vec![(
        "evaluation".into(),
        Value::Record(vec![("penalty_constant".into(), Value::Real(0.1))]),
    )]);
    let error = registry
        .call(
            "optimize_gradient",
            &arguments(positional(&registry), vec![("options", policy.clone())]),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(error.message.contains("constraints"), "{}", error.message);
    let output = registry
        .call(
            "optimize_gradient",
            &arguments(
                positional(&registry),
                vec![
                    ("options", policy),
                    (
                        "constraints",
                        Value::Callback(CallbackCell::new(LowerLimit)),
                    ),
                ],
            ),
        )
        .unwrap()
        .value;
    let violation = required(&output, "constraint_violation").as_real().unwrap();
    assert!(violation >= 0.0);
    assert!(required(&output, "feasible").as_bool().is_ok());
}

/// Construct a one-dimensional `DesignBox` object over `[lower, upper]`.
fn design_box(registry: &Registry, lower: f64, upper: f64) -> Value {
    Value::Object(
        registry
            .new_object(
                "DesignBox",
                &arguments(vec![vector(&[lower]), vector(&[upper])], vec![]),
            )
            .unwrap()
            .object,
    )
}

/// Custom acquisition that scores each design by the latent standard deviation of the scope model.
struct DeviationAcquisition {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for DeviationAcquisition {
    /// Ask `point.surrogate_prediction` for the rows and return their standard deviations.
    fn call(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let values = args.as_list().unwrap();
        assert_eq!(values.len(), 3, "designs, current_best, exploration");
        let request = Value::Record(vec![
            ("points".into(), values[0].clone()),
            ("uncertainty_kind".into(), Value::Text("latent".into())),
        ]);
        let prediction = scope
            .request("point.surrogate_prediction", &request)
            .map_err(|error| HostFailure::new(error.message))?;
        assert_eq!(
            required(&prediction, "uncertainty_kind").as_text().unwrap(),
            "latent"
        );
        Ok(required(&prediction, "standard_deviation").clone())
    }
}

/// Stop request after the first completed iteration, with a call counter.
struct StopAfterFirst {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for StopAfterFirst {
    /// Return true for the record of iteration 1.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let record = &args.as_list().unwrap()[0];
        Ok(Value::Bool(
            required(record, "iteration").as_uint().unwrap() == 1,
        ))
    }
}

/// Bayesian optimization runs through the bridge with a host acquisition that queries the scope model,
/// a host stop request, and retained models that predict as objects; an unknown built-in name fails.
///
/// Regression: C, C++, and Julia callers cannot run the native Bayesian workflow, cannot reach the
/// model inside a custom acquisition, or lose the stop signal or the fitted models.
#[test]
fn bayesian_optimization_serves_host_acquisition_stop_and_models() {
    let registry = Registry::standard();
    let objective_calls = Rc::new(Cell::new(0));
    let acquisition_calls = Rc::new(Cell::new(0));
    let stop_calls = Rc::new(Cell::new(0));
    let options = Value::Record(vec![
        ("max_iterations".into(), Value::UInt(3)),
        ("initial_evaluations".into(), Value::UInt(3)),
        ("trial_batch_size".into(), Value::UInt(2)),
        ("acquisition_max_iterations".into(), Value::UInt(5)),
        ("hyperparameter_max_iterations".into(), Value::UInt(5)),
    ]);
    let output = registry
        .call(
            "bayesian_optimization",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::clone(&objective_calls),
                        fail: false,
                    })),
                    design_box(&registry, -1.0, 2.0),
                ],
                vec![
                    ("options", options),
                    ("seed", Value::UInt(4)),
                    (
                        "acquisition_function",
                        Value::Callback(CallbackCell::new(DeviationAcquisition {
                            calls: Rc::clone(&acquisition_calls),
                        })),
                    ),
                    (
                        "stop_callback",
                        Value::Callback(CallbackCell::new(StopAfterFirst {
                            calls: Rc::clone(&stop_calls),
                        })),
                    ),
                ],
            ),
        )
        .unwrap()
        .value;
    assert!(acquisition_calls.get() > 0);
    assert_eq!(stop_calls.get(), 1);
    assert_eq!(required(&output, "status").as_text().unwrap(), "stopped");
    assert_eq!(required(&output, "n_iterations").as_uint().unwrap(), 1);
    let (shape, _) = required(&output, "evaluated_points")
        .as_real_array()
        .unwrap();
    assert_eq!(shape[0], objective_calls.get());
    let history = required(&output, "history").as_list().unwrap();
    assert_eq!(history.len(), 1);
    assert!(matches!(
        required(&history[0], "acquisition_uncertainty_kind"),
        Value::None
    ));
    let surrogate = required(&output, "surrogate").as_object().unwrap();
    let prediction = registry
        .call_method(
            surrogate,
            "predict",
            &arguments(
                vec![Value::RealArray {
                    shape: vec![2, 1],
                    data: vec![0.0, 1.0],
                }],
                vec![],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(
        required(&prediction, "mean").as_real_array().unwrap().0,
        &[2]
    );
    assert_eq!(
        required(&prediction, "uncertainty_kind").as_text().unwrap(),
        "response"
    );

    let error = registry
        .call(
            "bayesian_optimization",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::new(Cell::new(0)),
                        fail: false,
                    })),
                    design_box(&registry, -1.0, 2.0),
                ],
                vec![(
                    "acquisition_function",
                    Value::Text("lower_confidence_bound".into()),
                )],
            ),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
}

/// Inequality `0.5 - x <= 0`: the feasible set is `x >= 0.5`.
struct LowerHalf;
impl HostCallback for LowerHalf {
    /// Reply with the list form `[inequality, equality]`.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::List(vec![vector(&[0.5 - point[0]]), vector(&[])]))
    }
}

/// Run `solve` on the squared norm over `[-2, 2]` from `x = 1` with extra keywords.
fn solve_square(registry: &Registry, keywords: Vec<(&str, Value)>) -> Result<Value, ErrorKind> {
    registry
        .call(
            "solve",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::new(Cell::new(0)),
                        fail: false,
                    })),
                    vector(&[1.0]),
                    domain(registry),
                ],
                keywords,
            ),
        )
        .map(|output| output.value)
        .map_err(|error| error.kind)
}

/// Build a record value from named entries.
fn record(entries: Vec<(&str, Value)>) -> Value {
    Value::Record(
        entries
            .into_iter()
            .map(|(name, value)| (name.into(), value))
            .collect(),
    )
}

/// `solve` runs every kind of native solver by its exact name, reads the options record of the variant,
/// and reports the native record in `details`; unknown names and keys fail before any callback.
///
/// Regression: C, C++, and Julia callers cannot reach the native workflow, a solver name or an options
/// layout differs from the native variant, or the native record of the solver is lost.
#[test]
fn solve_runs_each_native_solver_kind_with_its_options_record() {
    let registry = Registry::standard();
    let population = record(vec![(
        "options",
        record(vec![(
            "population",
            record(vec![
                ("population_size", Value::UInt(6)),
                ("max_iterations", Value::UInt(3)),
            ]),
        )]),
    )]);
    let cases = vec![
        ("sqp", Value::None, "constrained"),
        ("nelder-mead", Value::None, "nelder-mead"),
        (
            "pattern-search",
            Value::None,
            "unconstrained-pattern-search",
        ),
        ("quasi-newton", Value::None, "gradient"),
        ("limited-memory-bfgs", Value::None, "limited-memory-bfgs"),
        ("trust-region", Value::None, "trust-region"),
        ("differential-evolution", population, "population"),
        (
            "sampling",
            record(vec![(
                "options",
                record(vec![("max_evaluations", Value::UInt(5))]),
            )]),
            "population",
        ),
        (
            "bayesian",
            record(vec![
                (
                    "options",
                    record(vec![
                        ("max_iterations", Value::UInt(1)),
                        ("initial_evaluations", Value::UInt(3)),
                        ("trial_batch_size", Value::UInt(2)),
                    ]),
                ),
                ("seed", Value::UInt(2)),
            ]),
            "bayesian",
        ),
    ];
    for (solver, options, kind) in cases {
        let result = solve_square(
            &registry,
            vec![("solver", Value::Text(solver.into())), ("options", options)],
        )
        .unwrap_or_else(|error| panic!("{solver}: {error:?}"));
        let details = required(&result, "details");
        assert_eq!(
            required(details, "kind").as_text().unwrap(),
            kind,
            "{solver}"
        );
        assert!(
            matches!(required(details, "result"), Value::Record(_)),
            "{solver}"
        );
        assert!(
            required(required(&result, "counts"), "total")
                .as_uint()
                .unwrap()
                > 0,
            "{solver}"
        );
        assert_eq!(required(&result, "point").as_real_array().unwrap().0, &[1]);
    }
    assert_eq!(
        solve_square(
            &registry,
            vec![("solver", Value::Text("scipy-minimize".into()))]
        )
        .err(),
        Some(ErrorKind::InvalidInput)
    );
    assert_eq!(
        solve_square(
            &registry,
            vec![
                ("solver", Value::Text("differential-evolution".into())),
                ("options", record(vec![("population_size", Value::UInt(6))])),
            ],
        )
        .err(),
        Some(ErrorKind::InvalidInput)
    );
}

/// The workflow keywords of `solve` reach the native policies: a refinement phase, the evaluation logs,
/// a feasible-start recovery, and the returned-design tolerance on a constrained problem.
///
/// Regression: a workflow keyword is ignored, or the two-phase and recovery records do not reach hosts.
#[test]
fn solve_workflow_keywords_reach_the_native_policies() {
    let registry = Registry::standard();
    let result = solve_square(
        &registry,
        vec![
            ("solver", Value::Text("sampling".into())),
            (
                "options",
                record(vec![(
                    "options",
                    record(vec![("max_evaluations", Value::UInt(4))]),
                )]),
            ),
            ("refinement", Value::Text("nelder-mead".into())),
            ("log_evaluations", Value::Bool(true)),
        ],
    )
    .unwrap();
    assert_eq!(
        required(required(&result, "details"), "kind")
            .as_text()
            .unwrap(),
        "sequential"
    );
    assert!(matches!(
        required(&result, "search_result"),
        Value::Record(_)
    ));
    assert!(matches!(
        required(&result, "refinement_result"),
        Value::Record(_)
    ));
    assert!(matches!(
        required(&result, "returned_phase"),
        Value::Text(_)
    ));
    let log = required(&result, "objective_log");
    assert_eq!(
        required(log, "number_of_evaluations").as_uint().unwrap(),
        required(required(&result, "counts"), "objective")
            .as_uint()
            .unwrap()
    );

    // Start at the infeasible x = -1: the recovery runs first and the returned design meets x >= 0.5.
    let output = registry
        .call(
            "solve",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::new(Cell::new(0)),
                        fail: false,
                    })),
                    vector(&[-1.0]),
                    domain(&registry),
                ],
                vec![
                    ("constraints", Value::Callback(CallbackCell::new(LowerHalf))),
                    ("feasible_start", record(vec![])),
                    ("return_constraint_tolerance", Value::Real(0.0)),
                ],
            ),
        )
        .unwrap()
        .value;
    assert!(matches!(
        required(&output, "feasibility_result"),
        Value::Record(_)
    ));
    assert!(required(&output, "feasible").as_bool().unwrap());
    let (_, point) = required(&output, "point").as_real_array().unwrap();
    assert!(point[0] >= 0.5 - 1e-9, "{point:?}");
    assert_eq!(
        required(&output, "constraint_violation").as_real().unwrap(),
        0.0
    );
}

/// Host bottom-up mapping: the performance measure is the design and no physical measure exists.
struct IdentityMapping;
impl HostCallback for IdentityMapping {
    /// Return a `MappingResponse` object built through the registry constructor.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let designs = args.as_list().unwrap()[0].clone();
        Registry::shared()
            .new_object("MappingResponse", &arguments(vec![designs], vec![]))
            .map(|output| Value::Object(output.object))
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// Objective mapper: the squared performance measure of each row, one column.
struct SquaredMeasure {
    columns: usize,
}
impl HostCallback for SquaredMeasure {
    /// Return `p^2` (and `(p - 1)^2` with two columns) for each row of the performance matrix.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, data) = args.as_list().unwrap()[0].as_real_array().unwrap();
        let rows = shape[0];
        let mut values = Vec::with_capacity(rows * self.columns);
        for &value in &data[..rows] {
            values.push(value * value);
            if self.columns == 2 {
                values.push((value - 1.0) * (value - 1.0));
            }
        }
        Value::real_array(vec![rows, self.columns], values)
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// Combined constraint mapper: inequality `0.5 - p <= 0` and no equality group (None).
struct CombinedHalf;
impl HostCallback for CombinedHalf {
    /// Return `[0.5 - p, None]` with one inequality column per row.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, data) = args.as_list().unwrap()[0].as_real_array().unwrap();
        let rows = shape[0];
        let inequality = data[..rows].iter().map(|value| 0.5 - value).collect();
        Ok(Value::List(vec![
            Value::real_array(vec![rows, 1], inequality)
                .map_err(|error| HostFailure::new(error.message))?,
            Value::None,
        ]))
    }
}

/// The mapped workflows run through the bridge: the combined constraint mapper bounds the scalar
/// optimum, the Pareto workflow returns two objective columns, and a combined mapper together with a
/// separate one fails before any model call.
///
/// Regression: C, C++, and Julia callers cannot run the mapped workflows, the combined mapper is
/// ignored, or the mixing rule does not reach hosts.
#[test]
fn mapped_workflows_take_host_mappings_and_the_combined_mapper() {
    let registry = Registry::standard();
    let mapping = || Value::Callback(CallbackCell::new(IdentityMapping));
    let result = registry
        .call(
            "optimize_quantities_of_interest",
            &arguments(
                vec![
                    mapping(),
                    vector(&[1.5]),
                    vector(&[-2.0]),
                    vector(&[2.0]),
                    Value::Callback(CallbackCell::new(SquaredMeasure { columns: 1 })),
                ],
                vec![("combined", Value::Callback(CallbackCell::new(CombinedHalf)))],
            ),
        )
        .unwrap()
        .value;
    let (_, design) = required(&result, "design").as_real_array().unwrap();
    assert!((design[0] - 0.5).abs() < 1e-4, "{design:?}");
    assert!(
        required(required(&result, "optimization"), "feasible")
            .as_bool()
            .unwrap()
    );
    assert!(
        required(&result, "number_of_evaluations")
            .as_uint()
            .unwrap()
            > 0
    );

    let pareto = registry
        .call(
            "optimize_quantities_of_interest_pareto",
            &arguments(
                vec![
                    mapping(),
                    vector(&[0.5]),
                    vector(&[-1.0]),
                    vector(&[2.0]),
                    Value::Callback(CallbackCell::new(SquaredMeasure { columns: 2 })),
                ],
                vec![(
                    "options",
                    record(vec![(
                        "options",
                        record(vec![
                            ("population_size", Value::UInt(6)),
                            ("max_iterations", Value::UInt(2)),
                        ]),
                    )]),
                )],
            ),
        )
        .unwrap()
        .value;
    let (shape, _) = required(&pareto, "objectives").as_real_array().unwrap();
    assert_eq!(shape[1], 2);
    assert!(shape[0] > 0);

    let error = registry
        .call(
            "optimize_quantities_of_interest",
            &arguments(
                vec![
                    mapping(),
                    vector(&[1.5]),
                    vector(&[-2.0]),
                    vector(&[2.0]),
                    Value::Callback(CallbackCell::new(SquaredMeasure { columns: 1 })),
                ],
                vec![
                    ("combined", Value::Callback(CallbackCell::new(CombinedHalf))),
                    (
                        "inequality",
                        Value::Callback(CallbackCell::new(CombinedHalf)),
                    ),
                ],
            ),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(
        error
            .message
            .contains("combined constraint mappers cannot be mixed"),
        "{}",
        error.message
    );
}

/// Host evaluator: performance deficit `x - 0.25` (satisfied for `x <= 0.25`), no physical requirement.
struct QuarterDeficit;
impl HostCallback for QuarterDeficit {
    /// Return a `DesignEvaluation` object with one performance column.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (shape, data) = args.as_list().unwrap()[0].as_real_array().unwrap();
        let rows = shape[0];
        let deficits = data[..rows].iter().map(|value| value - 0.25).collect();
        Registry::shared()
            .new_object(
                "DesignEvaluation",
                &arguments(
                    vec![
                        Value::real_array(vec![rows, 1], deficits)
                            .map_err(|error| HostFailure::new(error.message))?,
                    ],
                    vec![],
                ),
            )
            .map(|output| Value::Object(output.object))
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// The performance-score workflow minimizes the deficit score of a host evaluator and rejects an
/// unknown rule name. `geometric mean` keeps its space under the choice-name rule, so it names no rule.
///
/// Regression: C, C++, and Julia callers cannot run `optimize_performance_score`, or a near miss of a
/// rule name is accepted.
#[test]
fn performance_score_workflow_runs_a_host_evaluator() {
    let registry = Registry::standard();
    let run = |keywords: Vec<(&str, Value)>| {
        registry.call(
            "optimize_performance_score",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(QuarterDeficit)),
                    vector(&[1.0]),
                    vector(&[-1.0]),
                    vector(&[1.0]),
                ],
                keywords,
            ),
        )
    };
    let result = run(vec![("score_bad", Value::Text("worst-case".into()))])
        .unwrap()
        .value;
    let (_, design) = required(&result, "design").as_real_array().unwrap();
    assert!(design[0] < 1.0, "{design:?}");
    assert!(matches!(required(&result, "objective"), Value::Real(_)));
    let error = run(vec![("score_good", Value::Text("geometric mean".into()))]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
}

/// With constraints and a merit record, both standalone line searches minimize the evaluator merit and
/// keep the decomposition record of the accepted design; without them the record stays None.
///
/// Regression: C, C++, and Julia callers cannot run the evaluator form of the line searches, or the
/// accepted decomposition record is lost.
#[test]
fn line_searches_take_an_evaluator_form_with_the_accepted_record() {
    let registry = Registry::standard();
    let search = |name: &str, keywords: Vec<(&str, Value)>| {
        registry
            .call(
                name,
                &arguments(
                    vec![
                        Value::Callback(CallbackCell::new(Objective {
                            calls: Rc::new(Cell::new(0)),
                            fail: false,
                        })),
                        vector(&[1.0]),
                        vector(&[-1.0]),
                        Value::Real(1.0),
                    ],
                    keywords,
                ),
            )
            .unwrap()
            .value
    };
    for name in ["golden_section_search", "backtracking_search"] {
        let plain = search(name, vec![]);
        assert!(
            matches!(required(&plain, "accepted_evaluation"), Value::None),
            "{name}"
        );
        let merit = search(
            name,
            vec![
                ("constraints", Value::Callback(CallbackCell::new(LowerHalf))),
                (
                    "evaluation",
                    record(vec![("penalty_constant", Value::Real(0.01))]),
                ),
            ],
        );
        let accepted = required(&merit, "accepted_evaluation");
        assert!(
            matches!(required(accepted, "constraints"), Value::Object(_)),
            "{name}"
        );
        let (_, point) = required(&merit, "point").as_real_array().unwrap();
        // The penalty (residual squares divided by 0.01) keeps the step near the boundary x = 0.5.
        assert!(point[0] > 0.3, "{name}: {point:?}");
    }
}

/// Run one constrained method on the squared norm over `[-2, 2]` from `x = 1` with the given
/// constraints callback and keywords. Return the result record, or the error of the call.
fn constrained_square(
    registry: &Registry,
    method: &str,
    constraints: Value,
    keywords: Vec<(&str, Value)>,
) -> Result<Value, BridgeError> {
    registry
        .call(
            "optimize_constrained",
            &arguments(
                vec![
                    Value::Text(method.into()),
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::new(Cell::new(0)),
                        fail: false,
                    })),
                    constraints,
                    vector(&[1.0]),
                    domain(registry),
                ],
                keywords,
            ),
        )
        .map(|output| output.value)
}

/// The inner quasi-Newton options of a constrained method take the derivative controls of the
/// standalone gradient options, and the values reach the native inner settings: a run with valid
/// values succeeds, and a zero row cap fails with the native validation message.
///
/// Regression: the inner quasi-Newton reader rejects the `LocalOptions` keys `objective_relative_tolerance`,
/// `gradient_relative_points`, `hessian_relative_points`, `use_relative_step_size`, `evaluation_batch_size`,
/// and `retain_derivative_records` as unknown options, so C, C++, and Julia callers cannot set them for
/// the inner solve of the augmented Lagrangian method.
#[test]
fn inner_quasi_newton_options_take_the_derivative_controls() {
    let registry = Registry::standard();
    let run = |batch_size: u64| {
        let inner_options = record(vec![
            ("objective_relative_tolerance", Value::Real(1e-9)),
            ("gradient_relative_points", vector(&[-1.0, 1.0])),
            ("hessian_relative_points", Value::None),
            ("use_relative_step_size", Value::Bool(false)),
            ("evaluation_batch_size", Value::UInt(batch_size)),
            ("retain_derivative_records", Value::Bool(true)),
        ]);
        let options = record(vec![(
            "common",
            record(vec![
                ("max_iterations", Value::UInt(2)),
                ("retain_inner_results", Value::Bool(false)),
                ("inner_solver", Value::Text("quasi-newton".into())),
                ("inner_options", inner_options),
            ]),
        )]);
        constrained_square(
            &registry,
            "augmented-lagrangian",
            Value::Callback(CallbackCell::new(LowerLimit)),
            vec![("options", options)],
        )
    };
    let output = run(1).expect("valid inner controls");
    assert!(required(&output, "point").as_real_array().is_ok());
    let error = run(0).expect_err("a zero row cap");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(
        error.message,
        "invalid input: evaluation_batch_size must be positive when supplied"
    );
}

/// Residuals of `x <= 1.9` (strictly satisfied at the start `x = 1`) and of the equality `x = 0.5`.
struct HalfEquality;
impl HostCallback for HalfEquality {
    /// Return one inequality and one equality residual in the plain list form.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::List(vec![
            vector(&[point[0] - 1.9]),
            vector(&[point[0] - 0.5]),
        ]))
    }
}

/// An explicit None for a penalty or barrier function keeps the native formula: `penalty_function`
/// (squared exterior penalty) and `equality_penalty_function` (squared equality penalty) of the
/// penalty method, and `barrier_function` (natural-log barrier) and `equality_penalty_function` of the
/// barrier method. Each result equals the result with the key omitted.
///
/// Regression: the reader converts None as a callback, so the call fails with "expected a callback"
/// instead of selecting the default formula.
#[test]
fn penalty_methods_take_none_for_the_native_penalty_formulas() {
    let registry = Registry::standard();
    for (method, key) in [
        ("penalty", "penalty_function"),
        ("penalty", "equality_penalty_function"),
        ("barrier", "barrier_function"),
        ("barrier", "equality_penalty_function"),
    ] {
        let run = |extra: Option<(&str, Value)>| {
            let mut entries = vec![(
                "common",
                record(vec![
                    ("max_iterations", Value::UInt(2)),
                    ("retain_inner_results", Value::Bool(false)),
                    ("inner_solver", Value::Text("quasi-newton".into())),
                ]),
            )];
            entries.extend(extra);
            constrained_square(
                &registry,
                method,
                Value::Callback(CallbackCell::new(HalfEquality)),
                vec![("options", record(entries))],
            )
            .unwrap_or_else(|error| panic!("{method} {key}: {}", error.message))
        };
        let omitted = run(None);
        let explicit = run(Some((key, Value::None)));
        for name in [
            "point",
            "objective_value",
            "status",
            "n_iterations",
            "counts",
        ] {
            assert_eq!(
                format!("{:?}", required(&explicit, name)),
                format!("{:?}", required(&omitted, name)),
                "{method} {key} {name}"
            );
        }
    }
}

/// Penalty and barrier start their `common` controls from `PenaltyOptions::default()`, so a partial
/// `common` record keeps 100 outer iterations. The penalty run has the constant violated residual
/// `0.5`, so it is never feasible and never converges. The barrier run has the inactive residual
/// `x - 1.9` and `duality_gap_tolerance = 0`, so its positive duality gap never passes. Both runs
/// therefore stop at the outer iteration limit.
///
/// Regression: the bridge starts the `common` record of penalty and barrier from the generic
/// `ConstrainedOptions::default()`, so both methods stop after 50 outer iterations.
#[test]
fn penalty_and_barrier_keep_the_native_outer_iteration_limit() {
    let registry = Registry::standard();
    for (method, constraints, keywords) in [
        (
            "penalty",
            Value::Callback(CallbackCell::new(PlainResidual { record: false })),
            vec![],
        ),
        (
            "barrier",
            Value::Callback(CallbackCell::new(InactiveLimit)),
            vec![("duality_gap_tolerance", Value::Real(0.0))],
        ),
    ] {
        let mut entries = vec![(
            "common",
            record(vec![
                ("inner_solver", Value::Text("quasi-newton".into())),
                ("retain_inner_results", Value::Bool(false)),
            ]),
        )];
        entries.extend(keywords);
        let result = constrained_square(
            &registry,
            method,
            constraints,
            vec![("options", record(entries))],
        )
        .unwrap_or_else(|error| panic!("{method}: {}", error.message));
        assert_eq!(
            required(&result, "n_iterations").as_uint().unwrap(),
            100,
            "{method}"
        );
        assert_eq!(
            required(&result, "status").as_text().unwrap(),
            "max_iterations",
            "{method}"
        );
    }
}

/// Host linear solver that forwards each SLP program to the native simplex solve with the options it
/// receives, or returns the native result of the infeasible program `x <= -1`, `x >= 1` on `[-2, 2]`.
struct ForwardingLinearSolver {
    infeasible: bool,
}
impl HostCallback for ForwardingLinearSolver {
    /// Return the native `solve_linear_program` record unchanged.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let registry = Registry::standard();
        let args = args.as_list().unwrap();
        let program = if self.infeasible {
            let constraints = record(vec![
                (
                    "inequality_matrix",
                    Value::RealArray {
                        shape: vec![2, 1],
                        data: vec![1.0, -1.0],
                    },
                ),
                ("inequality_rhs", vector(&[-1.0, -1.0])),
            ]);
            registry
                .new_object(
                    "LinearProgram",
                    &arguments(
                        vec![vector(&[1.0]), vector(&[-2.0]), vector(&[2.0])],
                        vec![("constraints", constraints)],
                    ),
                )
                .map(|output| Value::Object(output.object))
                .map_err(|error| HostFailure::new(error.message))?
        } else {
            args[0].clone()
        };
        registry
            .call(
                "solve_linear_program",
                &arguments(vec![program], vec![("options", args[1].clone())]),
            )
            .map(|output| output.value)
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// A host linear solver of SLP that returns native simplex records keeps their evidence: the pivot
/// tableaus of a retained program result and the Phase-I candidates of a failed program.
///
/// Regression: the program-result reader replaces a supplied `tableau` with None and supplied
/// `infeasibility_candidates` with an empty list, so a host solver loses the evidence that it reports.
#[test]
fn host_linear_solver_results_keep_the_tableaus_and_the_infeasibility_candidates() {
    let registry = Registry::standard();
    let run = |infeasible: bool| {
        let options = record(vec![
            ("common", record(vec![("max_iterations", Value::UInt(2))])),
            (
                "simplex_options",
                record(vec![
                    ("retain_history", Value::Bool(true)),
                    ("retain_tableau", Value::Bool(true)),
                ]),
            ),
        ]);
        let callbacks = record(vec![(
            "linear_solver",
            Value::Callback(CallbackCell::new(ForwardingLinearSolver { infeasible })),
        )]);
        constrained_square(
            &registry,
            "slp",
            Value::Callback(CallbackCell::new(LowerLimit)),
            vec![("options", options), ("callbacks", callbacks)],
        )
        .unwrap()
    };
    let forwarded = run(false);
    let mut pivots = Vec::new();
    for record in required(&forwarded, "history").as_list().unwrap() {
        let program = required(record, "program_result");
        if !matches!(program, Value::None) {
            pivots.extend_from_slice(required(program, "history").as_list().unwrap());
        }
    }
    assert!(!pivots.is_empty(), "the elastic programs make a pivot");
    for pivot in &pivots {
        assert!(matches!(
            required(pivot, "tableau"),
            Value::RealArray { shape, .. } if shape.len() == 2
        ));
    }
    let failed = run(true);
    let failure = required(&failed, "subproblem_failure");
    assert_eq!(required(failure, "status").as_text().unwrap(), "infeasible");
    let candidates = required(failure, "infeasibility_candidates")
        .as_list()
        .unwrap();
    assert!(!candidates.is_empty());
    for candidate in candidates {
        assert!(
            required(candidate, "separation")
                .as_real()
                .unwrap()
                .is_finite()
        );
    }
}

/// Host linear solver that records the tolerances of the simplex options it receives and forwards each
/// SLP program to the native simplex solve with those options.
struct RecordingLinearSolver {
    tolerances: Rc<std::cell::RefCell<Vec<(f64, f64)>>>,
}
impl HostCallback for RecordingLinearSolver {
    /// Record `(feasibility_tolerance, optimality_tolerance)` and return the native program result.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let args = args.as_list().unwrap();
        let tolerance = |name: &str| required(&args[1], name).as_real().unwrap();
        self.tolerances.borrow_mut().push((
            tolerance("feasibility_tolerance"),
            tolerance("optimality_tolerance"),
        ));
        Registry::standard()
            .call(
                "solve_linear_program",
                &arguments(vec![args[0].clone()], vec![("options", args[1].clone())]),
            )
            .map(|output| output.value)
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// A supplied SLP `simplex_options` record keeps the sequential simplex defaults for its omitted keys:
/// with only `retain_history`, each elastic program still receives the tolerances 1e-6 of
/// `SequentialOptions::default()`.
///
/// Regression: the bridge reads a supplied `simplex_options` record over the generic
/// `SimplexOptions::default()`, so the programs receive the tolerances 1e-10 instead.
#[test]
fn a_partial_simplex_record_keeps_the_sequential_simplex_defaults() {
    let registry = Registry::standard();
    let tolerances = Rc::new(std::cell::RefCell::new(Vec::new()));
    let options = record(vec![
        ("common", record(vec![("max_iterations", Value::UInt(2))])),
        (
            "simplex_options",
            record(vec![("retain_history", Value::Bool(false))]),
        ),
    ]);
    let callbacks = record(vec![(
        "linear_solver",
        Value::Callback(CallbackCell::new(RecordingLinearSolver {
            tolerances: Rc::clone(&tolerances),
        })),
    )]);
    constrained_square(
        &registry,
        "slp",
        Value::Callback(CallbackCell::new(LowerLimit)),
        vec![("options", options), ("callbacks", callbacks)],
    )
    .unwrap();
    let tolerances = tolerances.borrow();
    assert!(!tolerances.is_empty(), "SLP solves at least one program");
    assert!(
        tolerances.iter().all(|&pair| pair == (1e-6, 1e-6)),
        "{tolerances:?}"
    );
}

/// Record each objective point and return `x^power` of the one coordinate.
struct RecordedPower {
    points: Rc<std::cell::RefCell<Vec<f64>>>,
    power: i32,
}
impl HostCallback for RecordedPower {
    /// Append the coordinate to `points` and return its power.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        self.points.borrow_mut().push(point[0]);
        Ok(Value::Real(point[0].powi(self.power)))
    }
}

/// Residual `[x - 1.9]` of the constraint `x <= 1.9`. It stays inactive on the path from `x = 1` to
/// the minimum `x = 0` of `x^4`.
struct InactiveLimit;
impl HostCallback for InactiveLimit {
    /// Return one inequality residual and no equality.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::List(vec![vector(&[point[0] - 1.9]), vector(&[])]))
    }
}

/// In `solve`, a partial `common` record of a constrained method keeps the other common defaults of
/// that method. With only `objective_tolerance = 0`, the minimization of `x^4` from `x = 1` never meets
/// the objective test: SQP runs its default 100 outer iterations, and MMA (default 1000) passes 50
/// iterations until the evaluation budget stops it. The augmented Lagrangian method with only
/// `retain_inner_results = false` calls the objective at the same points as without a record, so it
/// keeps its 1e-6 derivative steps.
///
/// Regression: the `solve` reader starts a supplied `common` record from the generic constrained
/// defaults, so SQP, SLP, and MMA stop after 50 outer iterations and the augmented Lagrangian method
/// takes the generic derivative step.
#[test]
fn solve_keeps_the_method_defaults_beside_a_partial_common_record() {
    let registry = Registry::standard();
    let run = |solver: &str, power: i32, common: Option<Value>, keywords: Vec<(&str, Value)>| {
        let points = Rc::new(std::cell::RefCell::new(Vec::new()));
        let options = common.map_or(Value::None, |common| record(vec![("common", common)]));
        let mut keywords = keywords;
        keywords.extend([("solver", Value::Text(solver.into())), ("options", options)]);
        let result = registry
            .call(
                "solve",
                &arguments(
                    vec![
                        Value::Callback(CallbackCell::new(RecordedPower {
                            points: Rc::clone(&points),
                            power,
                        })),
                        vector(&[1.0]),
                        domain(&registry),
                    ],
                    keywords,
                ),
            )
            .unwrap_or_else(|error| panic!("{solver}: {}", error.message))
            .value;
        let points = points.borrow().clone();
        (result, points)
    };
    let iterations = |result: &Value| required(result, "n_iterations").as_uint().unwrap();
    let exact = || Some(record(vec![("objective_tolerance", Value::Real(0.0))]));

    let (sqp, _) = run("sqp", 4, exact(), vec![]);
    assert_eq!(iterations(&sqp), 100);
    assert_eq!(
        required(&sqp, "status").as_text().unwrap(),
        "max_iterations"
    );

    let inactive = || {
        (
            "constraints",
            Value::Callback(CallbackCell::new(InactiveLimit)),
        )
    };
    let (mma, _) = run(
        "mma",
        4,
        exact(),
        vec![inactive(), ("evaluation_budget", Value::UInt(600))],
    );
    assert!(iterations(&mma) > 50, "{}", iterations(&mma));

    let active = || {
        (
            "constraints",
            Value::Callback(CallbackCell::new(LowerLimit)),
        )
    };
    let (_, omitted) = run("augmented-lagrangian", 2, None, vec![active()]);
    let (_, partial) = run(
        "augmented-lagrangian",
        2,
        Some(record(vec![("retain_inner_results", Value::Bool(false))])),
        vec![active()],
    );
    assert_eq!(partial, omitted);
}

/// A constrained result that keeps quasi-Newton inner results is a valid record: the default
/// augmented Lagrangian run and a penalty run with the quasi-Newton inner solver return each retained
/// inner result with one `method` key, `quasi-newton`.
///
/// Regression: the inner-result record adds a second `method` key to the quasi-Newton record, which
/// already names its direction method, so these calls fail with `duplicate record key: method`.
#[test]
fn retained_quasi_newton_inner_results_have_one_method_key() {
    let registry = Registry::standard();
    let quasi_newton = record(vec![(
        "common",
        record(vec![("inner_solver", Value::Text("quasi-newton".into()))]),
    )]);
    for (method, options) in [
        ("augmented-lagrangian", Value::None),
        ("penalty", quasi_newton),
    ] {
        let output = constrained_square(
            &registry,
            method,
            Value::Callback(CallbackCell::new(LowerLimit)),
            vec![("options", options)],
        )
        .unwrap_or_else(|error| panic!("{method}: {}", error.message));
        let history = required(&output, "history").as_list().unwrap();
        assert!(!history.is_empty(), "{method}");
        for iteration in history {
            let inner = required(iteration, "inner_result");
            let methods: Vec<&Value> = inner
                .as_record()
                .unwrap()
                .iter()
                .filter(|(key, _)| key == "method")
                .map(|(_, value)| value)
                .collect();
            assert_eq!(methods.len(), 1, "{method}");
            assert_eq!(methods[0].as_text().unwrap(), "quasi-newton", "{method}");
        }
    }
}

/// Run `bayesian_optimization` on the squared norm over `[-1, 2]` with the constraint `x >= 0.5` and modeled
/// feasibility, a small budget, and extra option entries.
fn modeled_feasibility_run(
    registry: &Registry,
    extra: Vec<(&str, Value)>,
) -> Result<Value, BridgeError> {
    let mut options = vec![
        ("max_iterations", Value::UInt(2)),
        ("initial_evaluations", Value::UInt(3)),
        ("trial_batch_size", Value::UInt(2)),
        ("acquisition_max_iterations", Value::UInt(5)),
        ("hyperparameter_max_iterations", Value::UInt(5)),
        ("modeled_feasibility", Value::Bool(true)),
    ];
    options.extend(extra);
    registry
        .call(
            "bayesian_optimization",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(Objective {
                        calls: Rc::new(Cell::new(0)),
                        fail: false,
                    })),
                    design_box(registry, -1.0, 2.0),
                ],
                vec![
                    ("options", record(options)),
                    ("seed", Value::UInt(4)),
                    ("constraints", Value::Callback(CallbackCell::new(LowerHalf))),
                ],
            ),
        )
        .map(|output| output.value)
}

/// Modeled feasibility runs through the bridge: each record names its score kind and keeps the probability of
/// feasibility of its candidates and a `FeasibilityModel` object whose `probability` gives the same values; the
/// result counts model fits and acquisition rows; and each work budget stops the run with its own status,
/// which is not a success.
///
/// Fixture: one inequality column, two candidates per iteration, two iterations; the budgets are one model fit
/// (the initial fit uses it, so the first iteration cannot fit its feasibility model) and one acquisition row
/// (the first acquisition search needs more).
/// Regression: C, C++, and Julia callers cannot set the study options, lose `acquisition_kind`,
/// `predicted_feasibility`, `previous_feasibility_model`, `model_fits`, or `acquisition_rows`, or receive
/// another status than the native budget stop.
#[test]
fn bayesian_modeled_feasibility_reports_kinds_feasibility_and_work_budgets() {
    let registry = Registry::standard();
    let output = modeled_feasibility_run(&registry, vec![]).expect("modeled feasibility");
    let history = required(&output, "history").as_list().unwrap();
    assert!(!history.is_empty());
    for iteration in history {
        let kind = required(iteration, "acquisition_kind").as_text().unwrap();
        assert!(
            matches!(kind, "feasibility" | "feasibility_weighted"),
            "{kind}"
        );
        let (shape, feasibility) = required(iteration, "predicted_feasibility")
            .as_real_array()
            .unwrap();
        assert_eq!(shape, &[2]);
        assert!(feasibility.iter().all(|value| (0.0..=1.0).contains(value)));
        let model = required(iteration, "previous_feasibility_model")
            .as_object()
            .unwrap();
        let probability = registry
            .call_method(
                model,
                "probability",
                &arguments(
                    vec![required(iteration, "candidate_points").clone()],
                    vec![],
                ),
            )
            .unwrap()
            .value;
        for (redrawn, stored) in probability
            .as_real_array()
            .unwrap()
            .1
            .iter()
            .zip(feasibility)
        {
            assert!((redrawn - stored).abs() <= 1e-12, "{redrawn} {stored}");
        }
        let tolerances = registry
            .call_method(model, "tolerances", &arguments(vec![], vec![]))
            .unwrap()
            .value;
        assert_eq!(tolerances.as_real_array().unwrap().0, &[1]);
        let models = registry
            .call_method(model, "inequality_models", &arguments(vec![], vec![]))
            .unwrap()
            .value;
        assert_eq!(models.as_list().unwrap().len(), 1);
    }
    assert!(required(&output, "model_fits").as_uint().unwrap() > 0);
    assert!(required(&output, "acquisition_rows").as_uint().unwrap() > 0);
    for name in ["max_model_fits", "max_acquisition_rows"] {
        let output = modeled_feasibility_run(&registry, vec![(name, Value::UInt(1))])
            .unwrap_or_else(|error| panic!("{name}: {}", error.message));
        assert_eq!(required(&output, "status").as_text().unwrap(), name);
        assert!(!required(&output, "success").as_bool().unwrap(), "{name}");
        assert!(
            !required(&output, "useful_completion").as_bool().unwrap(),
            "{name}"
        );
    }
}

/// Host inner optimizer of a penalty method that returns its start with a fixed status name.
struct FixedStatusInner {
    status: &'static str,
}
impl HostCallback for FixedStatusInner {
    /// Return `{point, status, n_iterations, message}` with the start point `[point, bounds, budget][0]`.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let point = args.as_list().unwrap()[0].clone();
        Ok(record(vec![
            ("point", point),
            ("status", Value::Text(self.status.into())),
            ("n_iterations", Value::None),
            ("message", Value::Text("fixed status".into())),
        ]))
    }
}

/// A host inner optimizer may report the surrogate work-budget statuses `max_model_fits` and
/// `max_acquisition_rows`: the retained custom inner result keeps them, and an unknown name is an input error
/// that lists the canonical status names.
///
/// Regression: the bridge status parser of host solver records lacks the two statuses of the Bayesian work
/// budgets, so a C, C++, or Julia solver that reports them fails with `unknown native optimization status`.
#[test]
fn custom_inner_results_keep_the_surrogate_budget_statuses() {
    let registry = Registry::standard();
    let run = |status: &'static str| {
        constrained_square(
            &registry,
            "penalty",
            Value::Callback(CallbackCell::new(LowerLimit)),
            vec![
                (
                    "options",
                    record(vec![(
                        "common",
                        record(vec![("max_iterations", Value::UInt(1))]),
                    )]),
                ),
                (
                    "callbacks",
                    record(vec![(
                        "inner_optimizer",
                        Value::Callback(CallbackCell::new(FixedStatusInner { status })),
                    )]),
                ),
            ],
        )
    };
    for status in ["max_model_fits", "max_acquisition_rows"] {
        let output = run(status).unwrap_or_else(|error| panic!("{status}: {}", error.message));
        let history = required(&output, "history").as_list().unwrap();
        assert!(!history.is_empty(), "{status}");
        let inner = required(&history[0], "inner_result");
        assert_eq!(required(inner, "method").as_text().unwrap(), "custom");
        assert_eq!(required(inner, "status").as_text().unwrap(), status);
    }
    let error = run("budget_spent").expect_err("unknown status");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(
        error
            .message
            .starts_with("optimization status must be one of 'converged', 'optimal',")
            && error.message.ends_with("; got 'budget_spent'"),
        "{}",
        error.message
    );
}
