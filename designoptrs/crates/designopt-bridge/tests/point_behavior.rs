//! Behavior of the point optimization operations through the bridge.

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
/// Integer declarations survive construction. A basis can be used after tightening a bound.
#[test]
fn continuous_programs_require_explicit_relaxation_and_reuse_only_the_basis() {
    let registry = Registry::standard();
    let model = |upper: f64, integer: bool| {
        let mut keywords = vec![(
            "constraints",
            record(vec![
                (
                    "inequality_matrix",
                    Value::RealArray {
                        shape: vec![1, 2],
                        data: vec![1.0, 1.0],
                    },
                ),
                ("inequality_rhs", vector(&[4.0])),
            ]),
        )];
        if integer {
            keywords.push(("integer_variables", Value::List(vec![Value::UInt(0)])));
        }
        let args = arguments(
            vec![
                vector(&[-3.0, -2.0]),
                vector(&[0.0, 0.0]),
                vector(&[upper, 5.0]),
            ],
            keywords,
        );
        Value::Object(registry.new_object("LinearProgram", &args).unwrap().object)
    };
    let solve = |program, options| {
        registry.call(
            "simplex",
            &arguments(vec![program], vec![("options", options)]),
        )
    };
    assert!(solve(model(2.0, true), record(vec![])).is_err());
    let interior = |program| {
        registry.call(
            "solve_linear_interior_point",
            &arguments(vec![program], vec![]),
        )
    };
    assert!(interior(model(2.0, true)).is_err());
    let relaxed = interior(model(2.0, false)).unwrap().value;
    assert_eq!(required(&relaxed, "status").as_text().unwrap(), "optimal");
    assert!((required(&relaxed, "objective_value").as_real().unwrap() + 10.0).abs() < 1e-7);
    let parent = solve(
        model(2.0, false),
        record(vec![("retain_tableau", Value::Bool(true))]),
    )
    .unwrap()
    .value;
    assert!(matches!(required(&parent,"tableau"),Value::RealArray{shape,..} if shape == &[1,4]));
    let basis = required(&parent, "basis").clone();
    assert_eq!(required(&basis, "inequality_count").as_usize().unwrap(), 1);
    let warm = solve(model(1.0, false), record(vec![("warm_start", basis)]))
        .unwrap()
        .value;
    assert_eq!(required(&warm, "status").as_text().unwrap(), "optimal");
    assert!((required(&warm, "objective_value").as_real().unwrap() + 9.0).abs() < 1e-10);
}

struct StopProgram;
impl HostCallback for StopProgram {
    /// Stop on the first live predictor-corrector or splitting step.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let step = &args.as_list().unwrap()[0];
        assert_eq!(required(step, "iteration").as_usize().unwrap(), 1);
        Ok(Value::Bool(true))
    }
}

/// A bound optimum needs a certificate and the diagnostics of the selected method.
#[test]
fn quadratic_method_evidence_survives_the_bridge() {
    let registry = Registry::standard();
    let matrix = Value::RealArray {
        shape: vec![1, 1],
        data: vec![1.0],
    };
    let model = registry
        .new_object(
            "QuadraticProgram",
            &arguments(
                vec![matrix, vector(&[-4.0]), vector(&[-3.0]), vector(&[1.0])],
                vec![],
            ),
        )
        .unwrap()
        .object;
    for (name, key) in [("interior-point", "interior_point"), ("admm", "admm")] {
        let options = Value::Record(vec![("retain_history".into(), Value::Bool(true))]);
        let result = registry
            .call(
                "solve_quadratic_program",
                &arguments(
                    vec![Value::Object(model.clone()), vector(&[0.0])],
                    vec![("method", Value::Text(name.into())), ("options", options)],
                ),
            )
            .unwrap()
            .value;
        assert_eq!(required(&result, "status").as_text().unwrap(), "optimal");
        assert!(
            required(required(&result, "optimality_certificate"), "certified")
                .as_bool()
                .unwrap()
        );
        let history = required(&result, "history").as_list().unwrap();
        let stopped = registry
            .call(
                "solve_quadratic_program",
                &arguments(
                    vec![Value::Object(model.clone()), vector(&[0.0])],
                    vec![
                        ("method", Value::Text(name.into())),
                        ("progress", Value::Callback(CallbackCell::new(StopProgram))),
                    ],
                ),
            )
            .unwrap()
            .value;
        assert_eq!(required(&stopped, "status").as_text().unwrap(), "stopped");
        assert!(!required(&stopped, "success").as_bool().unwrap());
        let step = required(&history[0], key);
        assert!(
            required(step, "primal_residual")
                .as_real()
                .unwrap()
                .is_finite()
        );
    }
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

/// Omitted tolerances accept residuals up to `DEFAULT_CONSTRAINT_TOLERANCE`; counts match host calls.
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
    // A zero budget makes no host call.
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

/// List and record residual replies match the object reply, and a list without two families fails.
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

/// Controls of an inner solver need a named inner solver.
#[test]
fn inner_options_need_a_named_inner_solver() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let options = Value::Record(vec![(
        "inner_options".into(),
        Value::Record(vec![("seed".into(), Value::UInt(3))]),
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

/// A vectorized objective gets one matrix per generation and gives the scalar-host designs and values.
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

/// Gradient convergence callbacks receive one state record with both designs, not the older scalars.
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

/// A modified-Newton key is accepted only with `method="modified-newton"`.
#[test]
fn newton_option_requires_the_modified_newton_method() {
    let registry = Registry::standard();
    let run = |method: &str| {
        let objective = CallbackCell::new(Objective {
            calls: Rc::new(Cell::new(0)),
            fail: false,
        });
        let options = record(vec![("hessian_step", Value::Real(1e-3))]);
        registry.call(
            "optimize_gradient",
            &arguments(
                vec![
                    Value::Text(method.into()),
                    Value::Callback(objective),
                    vector(&[1.0]),
                    domain(&registry),
                ],
                vec![("options", options)],
            ),
        )
    };
    assert!(run("modified-newton").is_ok());
    let error = run("quasi-newton").unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(
        error.message,
        "hessian_step requires method=modified-newton"
    );
}

/// `hessian_differences` reaches modified Newton and trust region, and an unknown name lists the choices.
#[test]
fn hessian_differences_reaches_the_newton_type_solvers() {
    let registry = Registry::standard();
    let run = |operation: &str, method: Option<&str>, name: &str| {
        let objective = CallbackCell::new(Objective {
            calls: Rc::new(Cell::new(0)),
            fail: false,
        });
        let options = record(vec![("hessian_differences", Value::Text(name.into()))]);
        let mut positional = method
            .map(|method| vec![Value::Text(method.into())])
            .unwrap_or_default();
        positional.extend([
            Value::Callback(objective),
            vector(&[1.0]),
            domain(&registry),
        ]);
        registry.call(
            operation,
            &arguments(positional, vec![("options", options)]),
        )
    };
    for (operation, method) in [
        ("optimize_gradient", Some("modified-newton")),
        ("trust_region", None),
    ] {
        assert!(run(operation, method, "objective-two-probe").is_ok());
        // The native solver needs a gradient callback for this choice, so the error proves the value arrived.
        let error = run(operation, method, "gradient-differences").unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidInput);
        assert!(error.message.contains("requires a gradient callback"));
        let error = run(operation, method, "three-probe").unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidInput);
        assert_eq!(
            error.message,
            "hessian_differences must be one of 'objective-four-probe', 'objective-two-probe', \
             'gradient-differences'; got 'three-probe'"
        );
    }
    let error = run(
        "optimize_gradient",
        Some("quasi-newton"),
        "objective-two-probe",
    )
    .unwrap_err();
    assert_eq!(
        error.message,
        "hessian_differences requires method=modified-newton"
    );
}

/// For a squared norm, both the gradient and the Hessian product are twice the last input.
struct Twice;
impl HostCallback for Twice {
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, values) = args
            .as_list()
            .unwrap()
            .last()
            .unwrap()
            .as_real_array()
            .unwrap();
        Ok(vector(&[2.0 * values[0]]))
    }
}

/// The bridge routes matrix-free callbacks, gradient stencils and product counts.
#[test]
fn hessian_products_reach_the_trust_region_solver() {
    let registry = Registry::standard();
    let twice = || Value::Callback(CallbackCell::new(Twice));
    let output = registry
        .call(
            "hessian_vector_product",
            &arguments(
                vec![vector(&[1.0]), vector(&[3.0])],
                vec![("hessian_vector_function", twice())],
            ),
        )
        .unwrap()
        .value;
    assert_eq!(output.as_real_array().unwrap().1, &[6.0]);
    for mode in [
        ("hessian_vector_function", twice()),
        (
            "options",
            record(vec![(
                "hessian_vector_difference",
                Value::Text("central".into()),
            )]),
        ),
    ] {
        let objective = Value::Callback(CallbackCell::new(Objective {
            calls: Rc::new(Cell::new(0)),
            fail: false,
        }));
        let result = registry
            .call(
                "trust_region",
                &arguments(
                    vec![objective, vector(&[1.0]), domain(&registry)],
                    vec![("gradient", twice()), mode],
                ),
            )
            .unwrap()
            .value;
        assert_eq!(required(&result, "status").as_text().unwrap(), "converged");
        assert!(matches!(
            required(required(&result, "counts"), "hessian_vector_products"),
            Value::UInt(1)
        ));
    }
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

/// The gradient operation qualifies its design with a constraints callback, and a policy needs one.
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

/// Bayesian optimization takes a host acquisition and stop request, keeps models, and rejects unknown names.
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

/// The standalone and workflow calls expose the same interpolation models and witnesses.
#[test]
fn interpolation_history_preserves_samples_and_linear_rows() {
    let registry = Registry::standard();
    for name in ["cobyla", "uobyqa", "newuoa", "bobyqa", "lincoa"] {
        let (option, samples, count) = if name == "cobyla" {
            ("retain_simplex", "simplex", 2)
        } else {
            ("retain_model", "interpolation_points", 3)
        };
        for api in [name, "solve"] {
            let domain = if matches!(name, "uobyqa" | "newuoa") {
                Value::Object(
                    registry
                        .new_object(
                            "PointBounds",
                            &arguments(
                                vec![vector(&[f64::NEG_INFINITY]), vector(&[f64::INFINITY])],
                                vec![],
                            ),
                        )
                        .unwrap()
                        .object,
                )
            } else {
                domain(&registry)
            };
            let calls = Rc::new(Cell::new(0));
            let objective = Value::Callback(CallbackCell::new(Objective {
                calls: Rc::clone(&calls),
                fail: false,
            }));
            let mut keywords = vec![(
                "options",
                record(vec![
                    (option, Value::Bool(true)),
                    ("max_iterations", Value::UInt(1)),
                ]),
            )];
            if api == "solve" {
                keywords.push(("solver", Value::Text(name.into())));
            }
            if name == "lincoa" {
                keywords.push((
                    "linear_constraints",
                    record(vec![
                        (
                            "inequality_matrix",
                            Value::RealArray {
                                shape: vec![1, 1],
                                data: vec![-1.],
                            },
                        ),
                        ("inequality_rhs", vector(&[-0.5])),
                    ]),
                ));
            }
            let output = registry
                .call(
                    api,
                    &arguments(vec![objective, vector(&[1.]), domain], keywords),
                )
                .unwrap_or_else(|err| panic!("{api} {name}: {err:?}"))
                .value;
            let result = if api == "solve" {
                let details = required(&output, "details");
                assert_eq!(required(details, "kind").as_text().unwrap(), name);
                required(details, "result")
            } else {
                &output
            };
            assert_eq!(
                required(required(result, "counts"), "objective")
                    .as_uint()
                    .unwrap(),
                calls.get() as u64
            );
            let iteration = &required(result, "history").as_list().unwrap()[0];
            assert_eq!(
                required(iteration, samples).as_real_array().unwrap().0,
                &[count, 1]
            );
            if name == "lincoa" {
                assert!(matches!(
                    required(iteration, "constraints"),
                    Value::Object(_)
                ));
                assert!(matches!(
                    required(result, "final_constraints"),
                    Value::Object(_)
                ));
                assert!(required(result, "point").as_real_array().unwrap().1[0] >= 0.5 - 1e-6);
            }
        }
    }
}

/// `solve` runs each native solver with its options record, reports `details`, and rejects unknown names.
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
        ("truncated-newton", Value::None, "truncated-newton"),
        (
            "spectral-projected-gradient",
            Value::None,
            "spectral-projected-gradient",
        ),
        (
            "powell-conjugate-directions",
            Value::None,
            "powell-conjugate-directions",
        ),
        ("subplex", Value::None, "subplex"),
        ("implicit-filtering", Value::None, "implicit-filtering"),
        ("feasible-directions", Value::None, "constrained"),
        ("gradient-projection", Value::None, "constrained"),
        ("interior-point", Value::None, "constrained"),
        ("trust-region-sqp", Value::None, "constrained"),
        ("filter-sqp", Value::None, "constrained"),
        ("reduced-hessian-sqp", Value::None, "constrained"),
        ("generalized-reduced-gradient", Value::None, "constrained"),
        ("cobyqa", Value::None, "constrained"),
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

/// The workflow keywords of `solve` reach the refinement, log, recovery, and tolerance policies.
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

/// Mapped workflows take host mappings and the combined mapper, and reject combined plus separate mappers.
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

/// The performance-score workflow minimizes a host evaluator deficit and rejects an unknown rule name.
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
    // `geometric mean` keeps its space under the choice-name rule, so it names no rule.
    let error = run(vec![("score_good", Value::Text("geometric mean".into()))]).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
}

/// A known starting slope saves a callback and leaves the accepted trial slope available.
#[test]
fn wolfe_searches_return_counted_slope_evidence() {
    let registry = Registry::standard();
    for (name, reason) in [
        ("strong_wolfe_search", "strong-wolfe"),
        ("approximate_wolfe_search", "wolfe"),
    ] {
        let result = registry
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
                        Value::Real(2.0),
                    ],
                    vec![
                        ("trial_gradient", Value::Callback(CallbackCell::new(Twice))),
                        ("directional_derivative", Value::Real(-2.0)),
                    ],
                ),
            )
            .unwrap()
            .value;
        assert_eq!(
            required(&result, "acceptance_condition").as_text().unwrap(),
            reason
        );
        assert_eq!(
            required(&result, "n_gradient_evaluations")
                .as_usize()
                .unwrap(),
            1
        );
        let trial = required(&result, "accepted_trial");
        assert_eq!(
            required(trial, "directional_derivative").as_real().unwrap(),
            0.0
        );
    }
}

/// With constraints and a merit record, both line searches keep the accepted decomposition record.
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

/// Run one constrained method on the squared norm over `[-2, 2]` from `x = 1`.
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

/// A constrained option key that the selected method does not read is an input error.
#[test]
fn constrained_methods_reject_the_keys_they_do_not_read() {
    let registry = Registry::standard();
    let damped = || record(vec![("kind", Value::Text("damped-bfgs".into()))]);
    for (method, options, message) in [
        (
            "sqp",
            record(vec![("move_limit", Value::Real(0.5))]),
            "unknown sqp option: move_limit",
        ),
        (
            "slp",
            record(vec![("hessian", damped())]),
            "unknown slp option: hessian",
        ),
        (
            "augmented-lagrangian",
            record(vec![("stationarity", Value::None)]),
            "unknown augmented-lagrangian option: stationarity",
        ),
        (
            "penalty",
            record(vec![("barrier_function", Value::None)]),
            "unknown penalty option: barrier_function",
        ),
        (
            "mma",
            record(vec![(
                "common",
                record(vec![("objective_tolerance", Value::Real(0.0))]),
            )]),
            "unknown constrained common option: objective_tolerance",
        ),
        (
            "sqp",
            record(vec![(
                "hessian",
                record(vec![
                    ("kind", Value::Text("damped-bfgs".into())),
                    ("step", Value::Real(1e-3)),
                ]),
            )]),
            "unknown damped-BFGS Hessian option: step",
        ),
    ] {
        let error = constrained_square(
            &registry,
            method,
            Value::Callback(CallbackCell::new(LowerLimit)),
            vec![("options", options)],
        )
        .expect_err(message);
        assert_eq!(error.kind, ErrorKind::InvalidInput, "{method}");
        assert_eq!(error.message, message);
    }
}

/// The inner quasi-Newton options of a constrained method take the quasi-Newton derivative controls.
#[test]
fn inner_quasi_newton_options_take_the_derivative_controls() {
    let registry = Registry::standard();
    let run = |batch_size: u64| {
        let inner_options = record(vec![
            ("objective_relative_tolerance", Value::Real(1e-9)),
            ("gradient_relative_points", vector(&[-1.0, 1.0])),
            ("curvature_tolerance", Value::Real(1e-10)),
            ("use_relative_step_size", Value::Bool(false)),
            ("evaluation_batch_size", Value::UInt(batch_size)),
            ("retain_derivative_records", Value::Bool(true)),
        ]);
        let options = record(vec![
            ("common", record(vec![("max_iterations", Value::UInt(2))])),
            ("retain_inner_results", Value::Bool(false)),
            ("inner_solver", Value::Text("quasi-newton".into())),
            ("inner_options", inner_options),
        ]);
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

/// An explicit None for a penalty or barrier function selects the native formula, as an omitted key does.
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
            let mut entries = vec![
                ("common", record(vec![("max_iterations", Value::UInt(2))])),
                ("retain_inner_results", Value::Bool(false)),
                ("inner_solver", Value::Text("quasi-newton".into())),
            ];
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

/// Penalty and barrier keep their native 100 outer iterations beside a partial `common` record.
#[test]
fn penalty_and_barrier_keep_the_native_outer_iteration_limit() {
    let registry = Registry::standard();
    for (method, constraints, keywords) in [
        (
            // The constant residual 0.5 is always violated, so the penalty run never converges.
            "penalty",
            Value::Callback(CallbackCell::new(PlainResidual { record: false })),
            vec![],
        ),
        (
            // The residual `x - 1.9` is inactive and the zero gap tolerance never passes.
            "barrier",
            Value::Callback(CallbackCell::new(InactiveLimit)),
            vec![("duality_gap_tolerance", Value::Real(0.0))],
        ),
    ] {
        let mut entries = vec![
            (
                "common",
                record(vec![("retain_history", Value::Bool(true))]),
            ),
            ("inner_solver", Value::Text("quasi-newton".into())),
            ("retain_inner_results", Value::Bool(false)),
        ];
        entries.extend(keywords);
        let result = constrained_square(
            &registry,
            method,
            constraints,
            vec![("options", record(entries))],
        )
        .unwrap_or_else(|error| panic!("{method}: {}", error.message));
        // `PenaltyOptions::default()` gives 100; the generic `ConstrainedOptions::default()` gives 50.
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

/// Host SLP linear solver that returns the native simplex result, or the result of the infeasible `x <= -1`, `x >= 1`.
struct ForwardingLinearSolver {
    infeasible: bool,
}
impl HostCallback for ForwardingLinearSolver {
    /// Return the native `simplex` record unchanged.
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
                "simplex",
                &arguments(vec![program], vec![("options", args[1].clone())]),
            )
            .map(|output| output.value)
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// SLP keeps the pivot tableaus and Phase-I candidates of native simplex records from a host solver.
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

/// Host SLP linear solver that records the simplex tolerances it receives and solves natively.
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
                "simplex",
                &arguments(vec![args[0].clone()], vec![("options", args[1].clone())]),
            )
            .map(|output| output.value)
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// A partial SLP `simplex_options` record keeps the sequential simplex defaults for its omitted keys.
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
    // `SlpOptions::default()` gives 1e-6; the generic `SimplexOptions::default()` gives 1e-10.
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

/// Residual `[x - 1.9]` of `x <= 1.9`, inactive on the path from `x = 1` to the minimum `x = 0` of `x^4`.
struct InactiveLimit;
impl HostCallback for InactiveLimit {
    /// Return one inequality residual and no equality.
    fn call(&self, args: Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let (_, point) = args.as_list().unwrap()[0].as_real_array().unwrap();
        Ok(Value::List(vec![vector(&[point[0] - 1.9]), vector(&[])]))
    }
}

/// In `solve`, a partial `common` record of a constrained method keeps the other defaults of that method.
#[test]
fn solve_keeps_the_method_defaults_beside_a_partial_common_record() {
    let registry = Registry::standard();
    let run = |solver: &str, power: i32, options: Option<Value>, keywords: Vec<(&str, Value)>| {
        let points = Rc::new(std::cell::RefCell::new(Vec::new()));
        let options = options.unwrap_or(Value::None);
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
    let partial_common = || record(vec![("retain_history", Value::Bool(true))]);
    let exact = || {
        Some(record(vec![
            ("common", partial_common()),
            ("objective_tolerance", Value::Real(0.0)),
        ]))
    };

    // With `objective_tolerance = 0`, minimizing `x^4` from `x = 1` never meets the objective test.
    // SQP runs its default 100 outer iterations; the generic constrained default is 50.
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
    // MMA (default 1000 iterations) passes 50 iterations before the evaluation budget stops it.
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
    // Equal objective points show that the augmented Lagrangian method keeps its 1e-6 derivative steps.
    let (_, omitted) = run("augmented-lagrangian", 2, None, vec![active()]);
    let (_, partial) = run(
        "augmented-lagrangian",
        2,
        Some(record(vec![("common", partial_common())])),
        vec![active()],
    );
    assert_eq!(partial, omitted);
}

/// Retained quasi-Newton inner results of a constrained run have one `method` key, `quasi-newton`.
#[test]
fn retained_quasi_newton_inner_results_have_one_method_key() {
    let registry = Registry::standard();
    let quasi_newton = record(vec![("inner_solver", Value::Text("quasi-newton".into()))]);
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

/// Run `bayesian_optimization` on the squared norm over `[-1, 2]` with modeled feasibility of `x >= 0.5`.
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

/// Modeled feasibility reports score kinds, feasibility, and work counts; each budget stops without success.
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
    // The initial fit uses the one model fit, and the first acquisition search needs more than one row.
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

/// Custom inner results keep the surrogate budget statuses, and an unknown status name is an input error.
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

/// The `difference_scheme` common key reaches the native stencil, and an unknown name fails.
#[test]
fn constrained_difference_scheme_selects_the_iteration_stencil() {
    let registry = Registry::standard();
    let total_rows = |scheme: &str| {
        let options = record(vec![(
            "common",
            record(vec![
                ("max_iterations", Value::UInt(1)),
                ("difference_scheme", Value::Text(scheme.into())),
            ]),
        )]);
        let output = constrained_square(
            &registry,
            "sqp",
            Value::Callback(CallbackCell::new(LowerLimit)),
            vec![("options", options)],
        )
        .unwrap_or_else(|error| panic!("{scheme}: {}", error.message));
        required(required(&output, "counts"), "total")
            .as_uint()
            .unwrap()
    };
    assert!(total_rows("one-sided") < total_rows("central"));
    let error = constrained_square(
        &registry,
        "sqp",
        Value::Callback(CallbackCell::new(LowerLimit)),
        vec![(
            "options",
            record(vec![(
                "common",
                record(vec![("difference_scheme", Value::Text("forward".into()))]),
            )]),
        )],
    )
    .unwrap_err();
    assert!(error.message.contains("one-sided"), "{}", error.message);
}
