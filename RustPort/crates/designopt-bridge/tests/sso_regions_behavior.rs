//! Behavior qualification candidates for native SSO and region bindings.
//!
//! Root runs these after Wave 1 integration. No qualification ran while staging this file.

use designopt_bridge::{
    CallScope, CallbackCell, ErrorKind, HostCallback, HostFailure, ObjectCell, Registry, Value,
};
use designopt_core::{DesignBox, DesignEvaluation};
use ndarray::{Array1, Array2};
use std::{cell::Cell, rc::Rc};

/// Build the bridge argument envelope with copied positional and keyword values.
fn arguments(positional: Vec<Value>, keywords: Vec<(&str, Value)>) -> Value {
    Value::Record(vec![
        ("positional".into(), Value::List(positional)),
        (
            "keywords".into(),
            Value::Record(
                keywords
                    .into_iter()
                    .map(|(key, value)| (key.into(), value))
                    .collect(),
            ),
        ),
    ])
}
/// Read one required result field and retain useful failure diagnostics in the assertion.
fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.field(name).expect("record").expect(name)
}
/// Own a canonical native one-dimensional unit box for cross-family adapter qualification.
fn unit_box() -> Value {
    Value::Object(ObjectCell::new(
        "DesignBox",
        DesignBox::new(Array1::from_vec(vec![0.0]), Array1::from_vec(vec![1.0])).expect("unit box"),
    ))
}

/// Native callbacks produce sample-major deficits. The counter observes actual admitted leaf calls only.
struct Leaf {
    calls: Rc<Cell<usize>>,
    fail: bool,
}

/// Fail only the nested second call. Later outer low-fidelity calls must still reach the host.
struct NestedLeaf {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for NestedLeaf {
    /// Return actual sample-major deficits, with one controlled nested exception.
    fn call(&self, args: &Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        if self.calls.get() == 2 {
            return Err(HostFailure::new("handled nested failure"));
        }
        let rows = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?
            .0[0];
        let value =
            DesignEvaluation::new(Array2::from_elem((rows, 1), -1.0), Array2::zeros((rows, 0)))
                .map_err(|error| HostFailure::new(error.to_string()))?;
        Ok(Value::Object(ObjectCell::new("DesignEvaluation", value)))
    }
    /// No host thread-safety claim is needed for this owner-thread fixture.
    fn thread_safe(&self) -> bool {
        false
    }
}
/// Handle one nested low-model exception and request no high-fidelity rows.
struct NestedDecision {
    registry: Rc<Registry>,
    low: Value,
    nested: Cell<bool>,
}
impl HostCallback for NestedDecision {
    /// Demonstrate that a caught nested failure does not poison the enclosing evaluator's latch.
    fn call(&self, args: &Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        if !self.nested.replace(true) {
            let result = self.registry.call_method(
                self.low
                    .as_object()
                    .map_err(|error| HostFailure::new(error.message))?,
                "evaluate",
                &arguments(vec![values[0].clone()], vec![]),
            );
            let error = result.expect_err("controlled nested failure");
            assert_eq!(error.message, "handled nested failure");
        }
        let rows = values[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?
            .0[0];
        Value::bool_array(vec![rows], vec![false; rows])
            .map_err(|error| HostFailure::new(error.message))
    }
    /// Nested calls remain synchronous on the creating thread.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// Protect restoration of shared child latches after a handled nested callback failure.
#[test]
fn nested_low_model_failure_does_not_poison_later_outer_iterations() {
    let registry = Rc::new(Registry::standard());
    let calls = Rc::new(Cell::new(0));
    let low = registry
        .call(
            "NativeEvaluator.leaf",
            &arguments(
                vec![Value::Callback(CallbackCell::new(NestedLeaf {
                    calls: calls.clone(),
                }))],
                vec![],
            ),
        )
        .expect("low native leaf")
        .value;
    let high = registry
        .call(
            "NativeEvaluator.leaf",
            &arguments(
                vec![Value::Callback(CallbackCell::new(Leaf {
                    calls: Rc::new(Cell::new(0)),
                    fail: false,
                }))],
                vec![],
            ),
        )
        .expect("unused high native leaf")
        .value;
    let decision = Value::Callback(CallbackCell::new(NestedDecision {
        registry: registry.clone(),
        low: low.clone(),
        nested: Cell::new(false),
    }));
    let evaluator = registry
        .call(
            "NativeEvaluator.multi_fidelity",
            &arguments(vec![low, high, decision], vec![]),
        )
        .expect("native multi-fidelity evaluator")
        .value;
    let initial = Value::Object(ObjectCell::new(
        "DesignBox",
        DesignBox::new(Array1::from_vec(vec![0.25]), Array1::from_vec(vec![0.75]))
            .expect("initial box"),
    ));
    let options = Value::Record(vec![
        ("number_samples".into(), Value::UInt(2)),
        ("maximum_exploration_iterations".into(), Value::UInt(2)),
        ("maximum_consolidation_iterations".into(), Value::UInt(0)),
        ("fixed_exploration_iterations".into(), Value::Bool(true)),
        ("growth_rate".into(), Value::Real(0.1)),
    ]);
    let result = registry
        .call(
            "optimize_box",
            &arguments(
                vec![evaluator, initial, unit_box()],
                vec![("options", options), ("seed", Value::UInt(3))],
            ),
        )
        .expect("outer workflow survives handled nested failure")
        .value;
    assert_eq!(
        field(&result, "n_iterations")
            .as_usize()
            .expect("actual iterations"),
        2
    );
    assert_eq!(calls.get(), 3);
}
impl HostCallback for Leaf {
    /// Return one satisfying performance deficit per copied sample row, or a controlled original host failure.
    fn call(&self, args: &Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        if self.fail {
            return Err(HostFailure::new("original leaf failure"));
        }
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        let (shape, _) = values[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?;
        let evaluation = DesignEvaluation::new(
            Array2::from_elem((shape[0], 1), -1.0),
            Array2::zeros((shape[0], 0)),
        )
        .map_err(|error| HostFailure::new(error.to_string()))?;
        Ok(Value::Object(ObjectCell::new(
            "DesignEvaluation",
            evaluation,
        )))
    }
    /// These synchronous tests intentionally make no cross-thread callback claim.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// Protect native region factories, canonical object adapters, and exact unavailable measure evidence.
#[test]
fn box_region_keeps_exact_measure_and_canonical_box_state() {
    let registry = Registry::standard();
    let region = registry
        .call(
            "CandidateRegion.box_region",
            &arguments(vec![unit_box()], vec![]),
        )
        .expect("native region")
        .value;
    let object = region.as_object().expect("region object");
    let bounds = registry
        .call_method(object, "bounds", &arguments(vec![], vec![]))
        .expect("bounds")
        .value;
    bounds
        .as_object()
        .expect("canonical box")
        .with::<DesignBox, _>(|value| {
            assert_eq!(value.dimension(), 1);
            Ok(())
        })
        .expect("canonical state");
    let measure = registry
        .call(
            "estimate_region_measure",
            &arguments(vec![region.clone()], vec![]),
        )
        .expect("exact native measure")
        .value;
    assert!(field(&measure, "exact").as_bool().expect("Boolean exact"));
    assert_eq!(field(&measure, "value").as_real().expect("measure"), 1.0);
    assert!(matches!(field(&measure, "inside_count"), Value::None));
    let error = registry
        .call(
            "sample_region",
            &arguments(vec![region, Value::Real(1.5)], vec![]),
        )
        .expect_err("fractional count must fail");
    assert_eq!(error.kind, ErrorKind::Type);
}

/// Protect authoritative whole-leaf admission: rejected batches run no callback and spend no model rows.
#[test]
fn native_evaluator_work_limit_rejects_before_leaf_work() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let callback = Value::Callback(CallbackCell::new(Leaf {
        calls: calls.clone(),
        fail: false,
    }));
    let evaluator = registry
        .call("NativeEvaluator.leaf", &arguments(vec![callback], vec![]))
        .expect("leaf")
        .value;
    let samples = Value::real_array(vec![2, 1], vec![0.25, 0.75]).expect("samples");
    let result = registry
        .call_method(
            evaluator.as_object().expect("evaluator"),
            "evaluate",
            &arguments(
                vec![samples],
                vec![(
                    "model_work",
                    Value::Record(vec![("maximum_rows".into(), Value::UInt(0))]),
                )],
            ),
        )
        .expect("ordinary work limit")
        .value;
    assert_eq!(calls.get(), 0);
    assert_eq!(
        field(&result, "termination")
            .as_text()
            .expect("termination"),
        "work_limit"
    );
    assert!(matches!(field(&result, "evaluation"), Value::None));
    assert_eq!(
        field(field(&result, "model_work"), "total_rows")
            .as_usize()
            .expect("actual rows"),
        0
    );
    assert_eq!(
        field(field(&result, "work_limit"), "requested_rows")
            .as_usize()
            .expect("requested rows"),
        2
    );
}

/// Protect callback failure precedence and operation-local recovery for a retained native evaluator.
#[test]
fn retained_evaluator_reactivates_first_failure_latch_per_call() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let evaluator = registry
        .call(
            "NativeEvaluator.leaf",
            &arguments(
                vec![Value::Callback(CallbackCell::new(Leaf {
                    calls: calls.clone(),
                    fail: true,
                }))],
                vec![],
            ),
        )
        .expect("leaf")
        .value;
    for expected_calls in 1..=2 {
        let error = registry
            .call_method(
                evaluator.as_object().expect("evaluator"),
                "evaluate",
                &arguments(
                    vec![Value::real_array(vec![1, 1], vec![0.5]).expect("samples")],
                    vec![],
                ),
            )
            .expect_err("original callback failure");
        assert_eq!(error.kind, ErrorKind::CallbackFailed);
        assert_eq!(error.message, "original leaf failure");
        assert_eq!(calls.get(), expected_calls);
    }
}

/// Protect missing-statistic signals and strict Boolean/integer option domains.
#[test]
fn unavailable_statistics_and_strict_options_remain_truthful() {
    let registry = Registry::standard();
    let statistics = registry
        .call(
            "descriptive_statistics",
            &arguments(
                vec![Value::List(vec![Value::Real(2.0), Value::None])],
                vec![],
            ),
        )
        .expect("native summary")
        .value;
    assert_eq!(field(&statistics, "count").as_usize().expect("count"), 1);
    assert_eq!(
        field(&statistics, "missing").as_usize().expect("missing"),
        1
    );
    assert!(matches!(field(&statistics, "sample_variance"), Value::None));
    for invalid in [Value::Bool(true), Value::Real(2.0)] {
        let error = registry
            .call(
                "component_phase_iterations",
                &arguments(
                    vec![],
                    vec![(
                        "options",
                        Value::Record(vec![("number_samples".into(), invalid)]),
                    )],
                ),
            )
            .expect_err("strict integer option");
        assert_eq!(error.kind, ErrorKind::Type);
    }
    let error = registry
        .call(
            "component_phase_iterations",
            &arguments(
                vec![],
                vec![(
                    "options",
                    Value::Record(vec![("removed_setting".into(), Value::Bool(true))]),
                )],
            ),
        )
        .expect_err("unknown option");
    assert_eq!(error.message, "unknown sso_options option: removed_setting");
}

/// Protect the selected-box evidence and stage timings introduced in Wave 1, with diagnostics disabled.
#[test]
fn selected_component_box_cuts_keep_actual_evidence_and_timings() {
    let registry = Registry::standard();
    let region = registry
        .call(
            "CandidateRegion.box_region",
            &arguments(vec![unit_box()], vec![]),
        )
        .expect("region")
        .value;
    let region = registry
        .call_method(
            region.as_object().expect("region object"),
            "with_evidence",
            &arguments(
                vec![Value::real_array(vec![3, 1], vec![0.0, 0.5, 1.0]).expect("prior evidence")],
                vec![],
            ),
        )
        .expect("native evidence")
        .value;
    let layout = registry
        .new_object(
            "ComponentLayout",
            &arguments(
                vec![
                    Value::List(vec![Value::List(vec![Value::UInt(0)])]),
                    Value::UInt(1),
                ],
                vec![],
            ),
        )
        .expect("layout")
        .object;
    let options = Value::Record(vec![
        ("passes".into(), Value::Text("single".into())),
        ("order".into(), Value::Text("score-ascending".into())),
        ("maximum_candidates".into(), Value::UInt(1)),
        ("retain_diagnostics".into(), Value::Bool(false)),
    ]);
    let result = registry
        .call(
            "trim_components",
            &arguments(
                vec![
                    Value::List(vec![region]),
                    Value::Object(layout),
                    Value::real_array(vec![3, 1], vec![0.2, 0.8, 1.0]).expect("samples"),
                    Value::bool_array(vec![3], vec![true, true, false]).expect("acceptable"),
                    Value::bool_array(vec![3], vec![true, true, true]).expect("useful"),
                    Value::real_array(vec![3], vec![-1.0, -1.0, 1.0]).expect("scores"),
                ],
                vec![("options", options), ("seed", Value::UInt(1))],
            ),
        )
        .expect("native selected cut")
        .value;
    assert_eq!(
        field(&result, "candidates_evaluated")
            .as_usize()
            .expect("actual constructions"),
        1
    );
    assert_eq!(
        field(&result, "applied_box_components")
            .as_list()
            .expect("selected components")[0]
            .as_usize()
            .expect("component"),
        0
    );
    assert!(matches!(field(&result, "diagnostics"), Value::None));
    for stage in ["propose", "rank", "apply"] {
        let seconds = field(field(&result, "timings"), stage)
            .as_real()
            .expect("native stage time");
        assert!(seconds.is_finite() && seconds >= 0.0);
    }
    let selected = field(&result, "candidate_regions")
        .as_list()
        .expect("selected regions")[0]
        .as_object()
        .expect("selected region");
    let evidence = registry
        .call_method(selected, "definition", &arguments(vec![], vec![]))
        .expect("selected native evidence")
        .value;
    assert!(
        field(&evidence, "samples")
            .as_real_array()
            .expect("retained samples")
            .1
            .contains(&0.5)
    );
}

/// Request detailed replacement for every finite input row.
struct SelectAll;
impl HostCallback for SelectAll {
    /// Return exact Boolean row selection without model work.
    fn call(&self, args: &Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let rows = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?
            .0[0];
        Value::bool_array(vec![rows], vec![true; rows])
            .map_err(|error| HostFailure::new(error.message))
    }
    /// Keep the host selection callback owner-thread-affine.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// Protect lossless pure exception details after a partial native multi-fidelity work-limit stop.
#[test]
fn work_limit_exception_details_keep_plain_partial_deficit_evidence() {
    let registry = Registry::standard();
    let low_calls = Rc::new(Cell::new(0));
    let high_calls = Rc::new(Cell::new(0));
    let low = registry
        .call(
            "NativeEvaluator.leaf",
            &arguments(
                vec![Value::Callback(CallbackCell::new(Leaf {
                    calls: low_calls.clone(),
                    fail: false,
                }))],
                vec![],
            ),
        )
        .expect("low leaf")
        .value;
    let high = registry
        .call(
            "NativeEvaluator.leaf",
            &arguments(
                vec![Value::Callback(CallbackCell::new(Leaf {
                    calls: high_calls.clone(),
                    fail: false,
                }))],
                vec![],
            ),
        )
        .expect("high leaf")
        .value;
    let evaluator = registry
        .call(
            "NativeEvaluator.multi_fidelity",
            &arguments(
                vec![low, high, Value::Callback(CallbackCell::new(SelectAll))],
                vec![(
                    "model_work",
                    Value::Record(vec![("maximum_rows".into(), Value::UInt(1))]),
                )],
            ),
        )
        .expect("native composite")
        .value;
    let error = registry
        .call_method(
            evaluator.as_object().expect("evaluator object"),
            "__call__",
            &arguments(
                vec![Value::real_array(vec![1, 1], vec![0.5]).expect("samples")],
                vec![],
            ),
        )
        .expect_err("high batch must be refused");
    assert_eq!(error.kind, ErrorKind::Evaluation);
    let details = Value::from(
        *error
            .details
            .expect("structured native work-limit evidence"),
    );
    assert_eq!(
        field(&details, "schema").as_text().expect("schema"),
        "designopt.error-details/1"
    );
    assert_eq!(
        field(field(&details, "model_work"), "total_rows")
            .as_usize()
            .expect("actual rows"),
        1
    );
    assert_eq!(low_calls.get(), 1);
    assert_eq!(high_calls.get(), 0);
    let frames = field(&details, "partial_evaluation")
        .as_list()
        .expect("native partial frames");
    assert_eq!(frames.len(), 1);
    let deficits = field(&frames[0], "evaluation");
    assert!(matches!(deficits, Value::Record(_)));
    let (shape, data) = field(deficits, "performance_deficit")
        .as_real_array()
        .expect("plain native deficit matrix");
    assert_eq!(shape, &[1, 1]);
    assert_eq!(data, &[-1.0]);
    let (shape, data) = field(deficits, "physical_feasibility_deficit")
        .as_real_array()
        .expect("available zero-column physical group");
    assert_eq!(shape, &[1, 0]);
    assert!(data.is_empty());
}

/// Protect the production-only zero-admission error fixture sent to the C++ and Julia wrapper owners.
#[test]
fn zero_admission_composite_error_has_plain_details_before_host_calls() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let callback = Value::Callback(CallbackCell::new(Leaf {
        calls: calls.clone(),
        fail: true,
    }));
    let leaf = registry
        .call(
            "NativeEvaluator.leaf",
            &arguments(vec![callback.clone()], vec![]),
        )
        .expect("native leaf")
        .value;
    let composite = registry
        .call(
            "NativeEvaluator.multi_fidelity",
            &arguments(
                vec![leaf.clone(), leaf.clone(), callback],
                vec![(
                    "model_work",
                    Value::Record(vec![("maximum_rows".into(), Value::UInt(0))]),
                )],
            ),
        )
        .expect("capped native composite")
        .value;
    let error = registry
        .call_method(
            composite.as_object().expect("composite"),
            "__call__",
            &arguments(
                vec![Value::real_array(vec![1, 1], vec![0.5]).expect("samples")],
                vec![],
            ),
        )
        .expect_err("native admission refuses before every callback");
    assert_eq!(error.kind, ErrorKind::Evaluation);
    assert_eq!(calls.get(), 0);
    let details = Value::from(*error.details.expect("pure error details"));
    assert_eq!(
        field(&details, "schema").as_text().expect("schema"),
        "designopt.error-details/1"
    );
    assert_eq!(
        field(field(&details, "model_work"), "total_rows")
            .as_usize()
            .expect("actual work"),
        0
    );
    assert_eq!(
        field(field(&details, "work_limit"), "maximum_rows")
            .as_usize()
            .expect("limit"),
        0
    );
    assert_eq!(
        field(field(&details, "work_limit"), "requested_rows")
            .as_usize()
            .expect("requested rows"),
        1
    );
    assert_eq!(
        field(field(&details, "work_limit"), "operation_depth")
            .as_usize()
            .expect("nested limit depth"),
        1
    );
    assert!(
        field(&details, "partial_evaluation")
            .as_list()
            .expect("no invented partial rows")
            .is_empty()
    );
    let original = registry
        .call_method(
            leaf.as_object().expect("leaf"),
            "evaluate",
            &arguments(
                vec![Value::real_array(vec![1, 1], vec![0.5]).expect("samples")],
                vec![],
            ),
        )
        .expect_err("uncapped call preserves the original host failure");
    assert_eq!(original.kind, ErrorKind::CallbackFailed);
    assert_eq!(original.message, "original leaf failure");
    assert_eq!(calls.get(), 1);
}
