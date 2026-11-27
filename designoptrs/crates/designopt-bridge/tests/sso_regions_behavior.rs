//! Behavior of the native SSO and region operations through the shared bridge.

use designopt_bridge::{
    CallScope, CallbackCell, ErrorKind, HostCallback, HostFailure, ObjectCell, Registry, Value,
};
use designopt_core::{DesignBox, DesignEvaluation};
use ndarray::{Array1, Array2};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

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

/// Native callbacks produce sample-major deficits. The counter observes each leaf call.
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
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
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
}
/// Handle one nested low-model exception and request no high-fidelity rows.
struct NestedDecision {
    registry: Rc<Registry>,
    low: Value,
    nested: Cell<bool>,
}
impl HostCallback for NestedDecision {
    /// Demonstrate that a caught nested failure does not poison the enclosing evaluator's latch.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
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
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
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
    /// Return one true selection per row without model work.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let rows = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?
            .0[0];
        Value::bool_array(vec![rows], vec![true; rows])
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// Protect the native default policy: selected rows reach high fidelity and diagnostics report row counts.
#[test]
fn multi_fidelity_reports_row_counts_as_diagnostics() {
    let registry = Registry::standard();
    let leaf = |calls: &Rc<Cell<usize>>| {
        registry
            .call(
                "NativeEvaluator.leaf",
                &arguments(
                    vec![Value::Callback(CallbackCell::new(Leaf {
                        calls: calls.clone(),
                        fail: false,
                    }))],
                    vec![],
                ),
            )
            .expect("native leaf")
            .value
    };
    let low_calls = Rc::new(Cell::new(0));
    let high_calls = Rc::new(Cell::new(0));
    let evaluator = registry
        .call(
            "NativeEvaluator.multi_fidelity",
            &arguments(
                vec![
                    leaf(&low_calls),
                    leaf(&high_calls),
                    Value::Callback(CallbackCell::new(SelectAll)),
                ],
                vec![],
            ),
        )
        .expect("native composite")
        .value;
    let object = evaluator.as_object().expect("evaluator object");
    registry
        .call_method(
            object,
            "evaluate",
            &arguments(
                vec![Value::real_array(vec![2, 1], vec![0.25, 0.75]).expect("samples")],
                vec![],
            ),
        )
        .expect("evaluated rows");
    assert_eq!((low_calls.get(), high_calls.get()), (1, 1));
    let diagnostics = registry
        .call_method(object, "diagnostics", &arguments(vec![], vec![]))
        .expect("diagnostics")
        .value;
    assert_eq!(
        field(&diagnostics, "high_rows").as_usize().expect("rows"),
        2
    );
    assert_eq!(
        field(&diagnostics, "physical_policy")
            .as_text()
            .expect("policy"),
        "trust-low-fidelity"
    );
}

/// Read every text value of a native default record, including nested records.
fn text_values(value: &Value, output: &mut Vec<(String, String)>) {
    if let Value::Record(entries) = value {
        for (key, value) in entries {
            match value {
                Value::Text(text) => output.push((key.clone(), text.clone())),
                _ => text_values(value, output),
            }
        }
    }
}

/// Protect B-01: bindings report the native hyphenated names, and a default record reenters as options.
#[test]
fn native_default_records_use_hyphenated_names_and_reenter_as_options() {
    let registry = Registry::standard();
    for name in ["box_sso_defaults", "component_sso_defaults"] {
        let defaults = registry
            .call(name, &arguments(vec![], vec![]))
            .expect("defaults")
            .value;
        let mut values = Vec::new();
        text_values(&defaults, &mut values);
        assert!(!values.is_empty());
        for (key, text) in &values {
            assert!(!text.contains('_'), "{name}.{key} = {text}");
            // Requirement spaces are the one exact capitalized name, `Omega0` to `Omega3`.
            if key != "requirement_space" {
                assert_eq!(text, &text.to_lowercase(), "{name}.{key} = {text}");
            }
        }
    }
    let component = registry
        .call("component_sso_defaults", &arguments(vec![], vec![]))
        .expect("component defaults")
        .value;
    assert_eq!(
        field(field(&component, "trimming"), "passes")
            .as_text()
            .expect("passes"),
        "reduced"
    );
    let order = field(field(&component, "trimming"), "order").clone();
    let passes = field(field(&component, "trimming"), "passes").clone();
    registry
        .call(
            "component_phase_iterations",
            &arguments(
                vec![],
                vec![(
                    "options",
                    Value::Record(vec![(
                        "trimming".into(),
                        Value::Record(vec![("order".into(), order), ("passes".into(), passes)]),
                    )]),
                )],
            ),
        )
        .expect("native names reenter as options");
    let box_defaults = registry
        .call("box_sso_defaults", &arguments(vec![], vec![]))
        .expect("box defaults")
        .value;
    let mut reentered = Vec::new();
    for key in ["requirement_space", "trimming_order", "apply_leanness"] {
        reentered.push((key.to_owned(), field(&box_defaults, key).clone()));
    }
    let evaluator = Value::Callback(CallbackCell::new(Leaf {
        calls: Rc::new(Cell::new(0)),
        fail: false,
    }));
    reentered.push(("number_samples".to_owned(), Value::UInt(2)));
    reentered.push(("maximum_iterations".to_owned(), Value::UInt(1)));
    let result = registry
        .call(
            "optimize_box",
            &arguments(
                vec![evaluator, unit_box(), unit_box()],
                vec![("options", Value::Record(reentered))],
            ),
        )
        .expect("box options reenter")
        .value;
    let reason = field(&result, "termination_reason")
        .as_text()
        .expect("reason");
    assert!(!reason.contains('_'), "{reason}");
}

/// Answer one dynamic-provider callback with a fixed rule and count its calls.
struct ProviderCall {
    calls: Rc<Cell<usize>>,
    answer: fn(&Value) -> Value,
}
impl HostCallback for ProviderCall {
    /// Count the call and return the fixed answer for the positional arguments.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        Ok((self.answer)(&args))
    }
}
/// Return a data-only snapshot of the unit interval with default capabilities.
fn unit_snapshot(_: &Value) -> Value {
    Value::Record(vec![
        (
            "descriptor".into(),
            Value::Record(vec![
                (
                    "implementation".into(),
                    Value::Text("test.stateless".into()),
                ),
                ("schema_version".into(), Value::UInt(1)),
                ("configuration".into(), Value::Record(vec![])),
            ]),
        ),
        ("bounds".into(), unit_box()),
        ("sampling_box".into(), unit_box()),
        ("membership_box".into(), Value::None),
        ("capabilities".into(), Value::Record(vec![])),
    ])
}
/// Classify rows by the sign of x - 0.5, so x <= 0.5 is inside.
fn half_classification(args: &Value) -> Value {
    let (shape, data) = args.as_list().unwrap()[0].as_real_array().unwrap();
    let rows = shape[0];
    Value::Record(vec![
        (
            "is_inside".into(),
            Value::BoolArray {
                shape: vec![rows],
                data: data.iter().map(|x| *x <= 0.5).collect(),
            },
        ),
        (
            "score".into(),
            Value::RealArray {
                shape: vec![rows],
                data: data.iter().map(|x| x - 0.5).collect(),
            },
        ),
    ])
}

/// Protect the stateless provider declaration: a stateless provider gives the same classification
/// without snapshot host calls, and the default provider keeps its snapshot calls.
#[test]
fn stateless_providers_skip_snapshot_calls_with_equal_results() {
    let registry = Registry::standard();
    let run = |stateless: bool| {
        let snapshots = Rc::new(Cell::new(0));
        let classifications = Rc::new(Cell::new(0));
        let counted = |calls: &Rc<Cell<usize>>, answer: fn(&Value) -> Value| {
            Value::Callback(CallbackCell::new(ProviderCall {
                calls: Rc::clone(calls),
                answer,
            }))
        };
        let provider = vec![
            (
                "config_snapshot".into(),
                counted(&Rc::new(Cell::new(0)), unit_snapshot),
            ),
            (
                "classify".into(),
                counted(&classifications, half_classification),
            ),
        ];
        // The external snapshot callback returns the same callbacks in a new record.
        let snapshot = Value::Callback(CallbackCell::new(ReturnProvider {
            calls: Rc::clone(&snapshots),
            record: Value::Record(provider.clone()),
        }));
        let region = registry
            .call(
                "dynamic_region",
                &arguments(
                    vec![Value::Record(provider)],
                    vec![
                        ("snapshot", snapshot),
                        ("stateless", Value::Bool(stateless)),
                    ],
                ),
            )
            .unwrap()
            .value;
        let samples = Value::RealArray {
            shape: vec![3, 1],
            data: vec![0.25, 0.5, 0.75],
        };
        let output = registry
            .call_method(
                region.as_object().unwrap(),
                "classify",
                &arguments(vec![samples], vec![]),
            )
            .unwrap()
            .value;
        (
            format!("{:?}", field(&output, "is_inside")),
            snapshots.get(),
            classifications.get(),
        )
    };
    let (default_labels, default_snapshots, default_classifications) = run(false);
    let (stateless_labels, stateless_snapshots, stateless_classifications) = run(true);
    assert_eq!(stateless_labels, default_labels);
    assert_eq!(stateless_classifications, default_classifications);
    assert!(default_snapshots > 0);
    assert_eq!(stateless_snapshots, 0);
}

/// Return a fixed provider record from the external snapshot callback and count each call.
struct ReturnProvider {
    calls: Rc<Cell<usize>>,
    record: Value,
}
impl HostCallback for ReturnProvider {
    /// Count the call and return a new copy of the fixed provider record.
    fn call(&self, _args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        Ok(self.record.clone())
    }
}

/// Record in a shared flag that the host released this callback.
struct ReleaseProbe(Rc<Cell<bool>>);
impl HostCallback for ReleaseProbe {
    /// Return None. The probe only observes its release.
    fn call(&self, _args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        Ok(Value::None)
    }
}
impl Drop for ReleaseProbe {
    /// Mark the release of the callback.
    fn drop(&mut self) {
        self.0.set(true);
    }
}

/// Freeze a stateless host provider of the unit interval that classifies x <= 0.5 as inside.
/// `classifications` counts the host classifications. `released` turns true when the host callbacks drop.
fn half_interval_region(
    registry: &Registry,
    classifications: &Rc<Cell<usize>>,
    released: &Rc<Cell<bool>>,
) -> designopt_regions::Region {
    let provider = Value::Record(vec![
        (
            "config_snapshot".into(),
            Value::Callback(CallbackCell::new(ProviderCall {
                calls: Rc::new(Cell::new(0)),
                answer: unit_snapshot,
            })),
        ),
        (
            "classify".into(),
            Value::Callback(CallbackCell::new(ProviderCall {
                calls: Rc::clone(classifications),
                answer: half_classification,
            })),
        ),
        (
            "release_probe".into(),
            Value::Callback(CallbackCell::new(ReleaseProbe(Rc::clone(released)))),
        ),
    ]);
    let region = registry
        .call(
            "dynamic_region",
            &arguments(vec![provider], vec![("stateless", Value::Bool(true))]),
        )
        .unwrap()
        .value;
    region
        .as_object()
        .unwrap()
        .with::<designopt_regions::Region, _>(|region| Ok(region.clone()))
        .unwrap()
}

/// A frozen host-callback region can cross threads, but its host callbacks run only on their owner
/// thread. A query on a worker returns a callback failure and calls no host; the owner thread can
/// still query the region. When a worker drops the last copy, the owner thread releases the host
/// callbacks at its next region construction.
/// Regression: a host provider that cannot cross threads, a host callback that runs on a worker
/// thread, or host callbacks that are never released after a worker drops their region.
#[test]
fn host_regions_cross_threads_but_call_hosts_only_on_their_owner_thread() {
    use designopt_regions::{CandidateRegion, RegionError};
    let registry = Registry::standard();
    let classifications = Rc::new(Cell::new(0));
    let released = Rc::new(Cell::new(false));
    let region = half_interval_region(&registry, &classifications, &released);
    let rows = ndarray::array![[0.25], [0.75]];

    let (worker_result, region) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let result = region.classify(rows.view()).map(|output| output.is_inside);
                (result, region)
            })
            .join()
            .unwrap()
    });
    match worker_result {
        Err(RegionError::CallbackFailure { operation, message }) => {
            assert_eq!(operation, "classify");
            assert!(message.contains("owner thread"), "{message}");
        }
        other => panic!("a worker query returned {other:?}"),
    }
    assert_eq!(classifications.get(), 0);

    let labels = region.classify(rows.view()).unwrap().is_inside;
    assert_eq!(labels.to_vec(), [true, false]);
    assert_eq!(classifications.get(), 1);

    std::thread::scope(|scope| {
        scope.spawn(move || drop(region));
    });
    assert!(!released.get());
    let _next = half_interval_region(
        &registry,
        &Rc::new(Cell::new(0)),
        &Rc::new(Cell::new(false)),
    );
    assert!(released.get());
}

/// Sampler options take the DesignOptPy names of B1 rename 2, and the old names fail.
///
/// Regression: the bridge reads `maximum_proposals` or `batch_size` again, so C, C++, and Julia callers
/// use a spelling that DesignOptPy and the Python binding do not have.
#[test]
fn region_sampler_options_use_the_shared_names() {
    let registry = Registry::standard();
    let region = registry
        .call(
            "CandidateRegion.box_region",
            &arguments(vec![unit_box()], vec![]),
        )
        .expect("native region")
        .value;
    let options = Value::Record(vec![
        ("maximum_evaluations".into(), Value::UInt(100)),
        ("maximum_refill_batch_size".into(), Value::UInt(2)),
    ]);
    let result = registry
        .call(
            "sample_region",
            &arguments(
                vec![region.clone(), Value::UInt(3)],
                vec![("options", options)],
            ),
        )
        .expect("renamed options")
        .value;
    assert_eq!(
        field(&result, "samples").as_real_array().expect("rows").0,
        &[3, 1]
    );
    for old in ["maximum_proposals", "batch_size"] {
        let error = registry
            .call(
                "sample_region",
                &arguments(
                    vec![region.clone(), Value::UInt(3)],
                    vec![("options", Value::Record(vec![(old.into(), Value::UInt(5))]))],
                ),
            )
            .expect_err("old sampler name");
        assert_eq!(error.kind, ErrorKind::InvalidInput);
        assert!(error.message.contains(old), "{}", error.message);
    }
}

/// Cost of a family design: the number of groups of its assignment, so fewer groups cost less.
struct GroupCount;
impl HostCallback for GroupCount {
    /// Read the group count of the `AssignmentScheme` object that follows the design vector.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        let groups = values[1]
            .as_object()
            .and_then(|object| {
                object.with::<designopt_sso::family::AssignmentScheme, _>(|assignment| {
                    Ok(assignment.number_of_groups())
                })
            })
            .map_err(|error| HostFailure::new(error.message))?;
        Ok(Value::Real(groups as f64))
    }
}

/// Host outer search that asks the native cost of fixed label vectors through the scope service.
///
/// It records the bounds and the costs, ignores failed requests (to show that the native error wins),
/// and returns the first cheapest proposal with an output text.
struct FixedProposals {
    proposals: Vec<Vec<u64>>,
    bounds: Rc<RefCell<Vec<Vec<u64>>>>,
    costs: Rc<RefCell<Vec<Option<f64>>>>,
}
impl HostCallback for FixedProposals {
    /// Request each proposal once and select the cheapest answered one.
    fn call(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        for bound in values {
            let (_, data) = bound
                .as_index_array()
                .map_err(|error| HostFailure::new(error.message))?;
            self.bounds.borrow_mut().push(data.to_vec());
        }
        let mut best: Option<(f64, &Vec<u64>)> = None;
        for labels in &self.proposals {
            let request = Value::index_array(vec![labels.len()], labels.clone())
                .map_err(|error| HostFailure::new(error.message))?;
            let cost = scope
                .request("sso_regions.assignment_cost", &request)
                .and_then(|value| value.as_real())
                .ok();
            self.costs.borrow_mut().push(cost);
            if let Some(cost) = cost
                && best.is_none_or(|(lowest, _)| cost < lowest)
            {
                best = Some((cost, labels));
            }
        }
        let selected = best.map_or_else(Vec::new, |(_, labels)| labels.clone());
        Ok(Value::Record(vec![
            (
                "assignment_values".into(),
                Value::index_array(vec![selected.len()], selected)
                    .map_err(|error| HostFailure::new(error.message))?,
            ),
            ("output".into(), Value::Text("fixed proposals".into())),
        ]))
    }
}

/// Outcome of one custom family search: the result, the bounds that the host saw, and its costs.
type CustomSearch = (
    designopt_bridge::BridgeResult<Value>,
    Vec<Vec<u64>>,
    Vec<Option<f64>>,
);

/// Run a family search over three intervals with a host outer search and an optional explicit search.
///
/// Only products 0 and 1 overlap, so `[0, 0, 1]` (two groups) is the cheapest feasible assignment.
fn custom_family_search(proposals: Vec<Vec<u64>>, assignment_search: Option<&str>) -> CustomSearch {
    let registry = Registry::standard();
    let boxes = [[0.0, 1.0], [0.5, 1.5], [2.0, 3.0]]
        .into_iter()
        .map(|[lower, upper]| {
            Value::Object(ObjectCell::new(
                "DesignBox",
                DesignBox::new(Array1::from_vec(vec![lower]), Array1::from_vec(vec![upper]))
                    .expect("interval"),
            ))
        })
        .collect();
    let bounds = Rc::new(RefCell::new(Vec::new()));
    let costs = Rc::new(RefCell::new(Vec::new()));
    let mut options = vec![(
        "continuous".to_string(),
        Value::Record(vec![
            ("method".into(), Value::Text("coordinate-poll".into())),
            ("maximum_iterations".into(), Value::UInt(20)),
        ]),
    )];
    if let Some(search) = assignment_search {
        options.push(("assignment_search".into(), Value::Text(search.into())));
    }
    let result = registry
        .call(
            "optimize_product_family",
            &arguments(
                vec![Value::Callback(CallbackCell::new(GroupCount))],
                vec![
                    ("boxes", Value::List(boxes)),
                    ("options", Value::Record(options)),
                    ("seed", Value::UInt(3)),
                    (
                        "metaheuristic",
                        Value::Callback(CallbackCell::new(FixedProposals {
                            proposals,
                            bounds: Rc::clone(&bounds),
                            costs: Rc::clone(&costs),
                        })),
                    ),
                ],
            ),
        )
        .map(|output| output.value);
    let bounds = bounds.borrow().clone();
    let costs = costs.borrow().clone();
    (result, bounds, costs)
}

/// A host metaheuristic selects the custom family search, receives the reduced label bounds, asks the
/// cost of reduced and full labels through `sso_regions.assignment_cost`, and gets its selection back
/// as an `AssignmentScheme` object. A failed cost request is the error of the call, also when the host
/// ignores it, and another explicit search with a metaheuristic is an input error.
///
/// Regression: C, C++, and Julia callers cannot replace the outer assignment search, receive other
/// bounds or costs than the native custom search defines, or have invalid labels pass silently.
#[test]
fn host_metaheuristic_asks_assignment_costs_through_the_scope_service() {
    let (result, bounds, costs) = custom_family_search(
        vec![
            vec![0, 1],
            vec![1, 0],
            vec![5, 5, 9],
            vec![1, 2],
            vec![0, 0],
        ],
        None,
    );
    let result = result.expect("custom family search");
    assert_eq!(bounds, vec![vec![0, 0], vec![1, 2]]);
    assert_eq!(
        costs,
        vec![
            Some(2.0),
            Some(f64::INFINITY),
            Some(2.0),
            Some(3.0),
            Some(f64::INFINITY)
        ]
    );
    assert_eq!(
        field(&result, "assignment_search").as_text().expect("name"),
        "custom"
    );
    let groups = field(&result, "selected_assignment")
        .as_object()
        .expect("assignment object")
        .with::<designopt_sso::family::AssignmentScheme, _>(|assignment| {
            Ok(assignment.groups().to_vec())
        })
        .expect("groups");
    assert_eq!(groups, vec![0, 0, 1]);
    assert_eq!(
        field(&result, "metaheuristic_output")
            .as_text()
            .expect("text"),
        "fixed proposals"
    );

    // Reduced labels [2, 0] exceed the upper bound 1 of product 1.
    let (result, _, costs) = custom_family_search(vec![vec![2, 0], vec![0, 1]], None);
    let error = result.expect_err("invalid labels");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(
        error
            .message
            .ends_with("metaheuristic assignment is outside its integer bounds"),
        "{}",
        error.message
    );
    // The first error also answers every later request.
    assert_eq!(costs, vec![None, None]);

    let (result, _, _) = custom_family_search(vec![vec![0, 1]], Some("exhaustive"));
    let error = result.expect_err("unused metaheuristic");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(
        error.message,
        "metaheuristic needs assignment_search custom"
    );
}

/// Host base sampler that fills every requested row with one value and counts its calls.
struct ConstantSampler {
    value: f64,
    calls: Rc<Cell<usize>>,
}
impl HostCallback for ConstantSampler {
    /// Reply to `[box, count, seed]` with a `(count, box width)` matrix of one constant value.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        let width = values[0]
            .as_object()
            .and_then(|object| object.with::<DesignBox, _>(|bounds| Ok(bounds.dimension())))
            .map_err(|error| HostFailure::new(error.message))?;
        let count = values[1]
            .as_usize()
            .map_err(|error| HostFailure::new(error.message))?;
        Value::real_array(vec![count, width], vec![self.value; count * width])
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// Run one component feasible sampler on the unit interval with a constant host base sampler.
fn constant_component_samples(
    operation: &str,
    value: f64,
) -> (designopt_bridge::BridgeResult<Value>, usize) {
    let registry = Registry::standard();
    let region = registry
        .call(
            "CandidateRegion.box_region",
            &arguments(vec![unit_box()], vec![]),
        )
        .expect("native region")
        .value;
    let layout = Value::Object(
        registry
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
            .object,
    );
    let calls = Rc::new(Cell::new(0));
    let sampler = Value::Callback(CallbackCell::new(ConstantSampler {
        value,
        calls: Rc::clone(&calls),
    }));
    let result = registry
        .call(
            operation,
            &arguments(
                vec![Value::List(vec![region]), layout, Value::UInt(3)],
                vec![("sampler", sampler)],
            ),
        )
        .map(|output| output.value);
    (result, calls.get())
}

/// A host base sampler draws the proposals of both component feasible samplers, and native code still
/// rejects rows outside the proposal box.
///
/// Regression: C, C++, and Julia callers cannot replace the uniform proposals of
/// `sample_individual_feasible` and `sample_all_feasible`, or a sampler row outside the box passes.
#[test]
fn component_feasible_samplers_draw_proposals_from_a_host_sampler() {
    for operation in ["sample_individual_feasible", "sample_all_feasible"] {
        let (result, calls) = constant_component_samples(operation, 0.25);
        let result = result.expect("host proposals");
        assert!(calls > 0, "{operation}");
        let (shape, data) = field(&result, "samples").as_real_array().expect("rows");
        assert_eq!(shape, &[3, 1], "{operation}");
        assert!(data.iter().all(|value| *value == 0.25), "{operation}");

        let (result, _) = constant_component_samples(operation, 2.0);
        let error = result.expect_err("rows outside the box");
        assert_eq!(error.kind, ErrorKind::InvalidInput, "{operation}");
        assert!(
            error
                .message
                .contains("sampler samples must lie within the proposal box"),
            "{operation}: {}",
            error.message
        );
    }
}

/// Host evaluator that attaches a plain metadata record `{call, rows}` to every batch.
struct MetadataLeaf {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for MetadataLeaf {
    /// Build the evaluation through the registry constructor with its `metadata` keyword.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let rows = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?
            .0[0];
        let metadata = Value::Record(vec![
            ("call".into(), Value::UInt(self.calls.get() as u64)),
            ("rows".into(), Value::UInt(rows as u64)),
        ]);
        Registry::shared()
            .new_object(
                "DesignEvaluation",
                &arguments(
                    vec![Value::RealArray {
                        shape: vec![rows, 1],
                        data: vec![-1.0; rows],
                    }],
                    vec![("metadata", metadata)],
                ),
            )
            .map(|output| Value::Object(output.object))
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// Host snapshot that checks that it receives the evaluator argument and returns a plain record.
struct Snapshot {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for Snapshot {
    /// Return `{label, evaluator_is_callback}` for the one evaluator argument.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        Ok(Value::Record(vec![
            ("label".into(), Value::Text("leaf".into())),
            (
                "evaluator_is_callback".into(),
                Value::Bool(values.len() == 1 && matches!(values[0], Value::Callback(_))),
            ),
            ("scale".into(), Value::Real(f64::NEG_INFINITY)),
        ]))
    }
}

/// Plain host metadata travels unchanged from the evaluator to the box iteration records, and a host
/// `evaluator_snapshot` runs once with the evaluator and fills the result key.
///
/// Regression: C, C++, and Julia callers lose the metadata that their evaluator attaches, get no
/// snapshot record, or the bridge changes a returned plain value (for example a signed infinity).
#[test]
fn plain_evaluator_metadata_and_snapshot_reach_the_box_records() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let snapshots = Rc::new(Cell::new(0));
    let evaluator = Value::Callback(CallbackCell::new(MetadataLeaf {
        calls: Rc::clone(&calls),
    }));
    let domain = Value::Object(ObjectCell::new(
        "DesignBox",
        DesignBox::new(Array1::from_vec(vec![-1.0]), Array1::from_vec(vec![2.0])).expect("domain"),
    ));
    let options = Value::Record(vec![
        ("number_samples".into(), Value::UInt(4)),
        ("maximum_iterations".into(), Value::UInt(2)),
        ("save_evaluation_metadata".into(), Value::Bool(true)),
    ]);
    let result = registry
        .call(
            "optimize_box",
            &arguments(
                vec![evaluator, unit_box(), domain],
                vec![
                    ("options", options),
                    (
                        "evaluator_snapshot",
                        Value::Callback(CallbackCell::new(Snapshot {
                            calls: Rc::clone(&snapshots),
                        })),
                    ),
                ],
            ),
        )
        .expect("box run")
        .value;
    assert_eq!(snapshots.get(), 1);
    let snapshot = field(&result, "evaluator_snapshot");
    assert_eq!(field(snapshot, "label").as_text().expect("label"), "leaf");
    assert!(
        field(snapshot, "evaluator_is_callback")
            .as_bool()
            .expect("flag")
    );
    assert_eq!(
        field(snapshot, "scale").as_real().expect("scale"),
        f64::NEG_INFINITY
    );
    let iterations = field(&result, "iterations").as_list().expect("records");
    assert!(!iterations.is_empty());
    for (index, record) in iterations.iter().enumerate() {
        let metadata = field(record, "evaluation_metadata");
        assert_eq!(
            field(metadata, "call").as_uint().expect("call"),
            index as u64 + 1
        );
        assert_eq!(field(metadata, "rows").as_uint().expect("rows"), 4);
    }
    assert_eq!(calls.get(), iterations.len());

    // Without the option the records keep no metadata and the result keeps no snapshot.
    let result = registry
        .call(
            "optimize_box",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(MetadataLeaf {
                        calls: Rc::new(Cell::new(0)),
                    })),
                    unit_box(),
                    Value::Object(ObjectCell::new(
                        "DesignBox",
                        DesignBox::new(Array1::from_vec(vec![-1.0]), Array1::from_vec(vec![2.0]))
                            .expect("domain"),
                    )),
                ],
                vec![(
                    "options",
                    Value::Record(vec![
                        ("number_samples".into(), Value::UInt(4)),
                        ("maximum_iterations".into(), Value::UInt(1)),
                    ]),
                )],
            ),
        )
        .expect("box run")
        .value;
    assert!(matches!(field(&result, "evaluator_snapshot"), Value::None));
    for record in field(&result, "iterations").as_list().expect("records") {
        assert!(matches!(field(record, "evaluation_metadata"), Value::None));
    }
}

/// Host start-row metadata: `[call metadata, row] -> {row, call_rows}` from the batch record.
struct StartRows {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for StartRows {
    /// Copy the batch row count of the call metadata and add the zero-based start row.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        let call_rows = values[0]
            .field("rows")
            .map_err(|error| HostFailure::new(error.message))?
            .cloned()
            .unwrap_or(Value::None);
        Ok(Value::Record(vec![
            ("row".into(), values[1].clone()),
            ("call_rows".into(), call_rows),
        ]))
    }
}

/// With batched start evaluation, the host `start_batch_row_metadata` callback gives each start its own
/// metadata from the plain metadata of the one base call, and the selected evaluation keeps it.
///
/// Regression: C, C++, and Julia callers cannot derive start metadata from a batched base call, or the
/// selected compensation evaluation loses the metadata that the host derived.
#[test]
fn batched_compensation_starts_take_host_row_metadata() {
    let registry = Registry::standard();
    let base = registry
        .call(
            "NativeEvaluator.leaf",
            &arguments(
                vec![Value::Callback(CallbackCell::new(MetadataLeaf {
                    calls: Rc::new(Cell::new(0)),
                }))],
                vec![],
            ),
        )
        .expect("native leaf")
        .value;
    let derived = Rc::new(Cell::new(0));
    let options = Value::Record(vec![
        (
            "additional_starts".into(),
            Value::List(vec![
                Value::real_array(vec![1], vec![0.25]).expect("start"),
                Value::real_array(vec![1], vec![0.75]).expect("start"),
            ]),
        ),
        ("use_closest".into(), Value::Bool(false)),
        ("use_current".into(), Value::Bool(false)),
        ("batch_start_evaluation".into(), Value::Bool(true)),
        (
            "do_not_optimize_if_initial_is_valid".into(),
            Value::Bool(false),
        ),
        ("maximum_optimizations".into(), Value::UInt(0)),
        (
            "retention".into(),
            Value::Record(vec![("evaluations".into(), Value::Bool(true))]),
        ),
    ]);
    let evaluator = registry
        .call(
            "NativeEvaluator.compensation",
            &arguments(
                vec![
                    base,
                    Value::bool_array(vec![2], vec![true, false]).expect("mask"),
                    Value::real_array(vec![1], vec![0.0]).expect("lower"),
                    Value::real_array(vec![1], vec![1.0]).expect("upper"),
                ],
                vec![
                    ("options", options),
                    (
                        "start_batch_row_metadata",
                        Value::Callback(CallbackCell::new(StartRows {
                            calls: Rc::clone(&derived),
                        })),
                    ),
                ],
            ),
        )
        .expect("compensation evaluator")
        .value;
    let object = evaluator.as_object().expect("evaluator object");
    registry
        .call_method(
            object,
            "evaluate",
            &arguments(
                vec![Value::real_array(vec![1, 1], vec![0.5]).expect("A-space row")],
                vec![],
            ),
        )
        .expect("evaluated row");
    // The center and the two additional starts form one base call of three rows.
    assert_eq!(derived.get(), 3);
    let diagnostics = registry
        .call_method(object, "diagnostics", &arguments(vec![], vec![]))
        .expect("diagnostics")
        .value;
    let samples = field(&diagnostics, "samples").as_list().expect("rows");
    let selected = field(&samples[0], "selected_evaluation")
        .as_object()
        .expect("selected evaluation");
    let metadata = registry
        .call_method(selected, "metadata", &arguments(vec![], vec![]))
        .expect("metadata getter")
        .value;
    assert!(field(&metadata, "row").as_uint().expect("row") < 3);
    assert_eq!(field(&metadata, "call_rows").as_uint().expect("rows"), 3);
}

/// Read a list of zero-based row indices from a result record.
fn row_indices(value: &Value) -> Vec<u64> {
    value
        .as_list()
        .expect("row list")
        .iter()
        .map(|row| row.as_uint().expect("row index"))
        .collect()
}

/// Check that `all_requested_exclusions_removed` is true exactly when no residual exclusion row remains.
fn assert_exclusion_signal(record: &Value) {
    let rows = row_indices(field(record, "residual_exclusion_indices"));
    assert_eq!(
        field(record, "all_requested_exclusions_removed")
            .as_bool()
            .expect("signal"),
        rows.is_empty()
    );
    assert_eq!(
        field(record, "residual_exclusions")
            .as_usize()
            .expect("count"),
        rows.len()
    );
}

/// Host evaluator with the performance deficit `x - 0.5`: rows with `x <= 0.5` are good.
struct HalfDeficit;
impl HostCallback for HalfDeficit {
    /// Return one deficit per copied sample row.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        let (shape, data) = values[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?;
        let deficits = Array2::from_shape_vec(
            (shape[0], 1),
            data.iter().map(|value| value - 0.5).collect(),
        )
        .map_err(|error| HostFailure::new(error.to_string()))?;
        let evaluation = DesignEvaluation::new(deficits, Array2::zeros((shape[0], 0)))
            .map_err(|error| HostFailure::new(error.to_string()))?;
        Ok(Value::Object(ObjectCell::new(
            "DesignEvaluation",
            evaluation,
        )))
    }
}

/// Host box trimmer that forwards its five arguments to `trim_box` and returns the result unchanged.
struct ForwardingTrimmer {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for ForwardingTrimmer {
    /// Call `trim_box(samples, viable, orders, candidate, options=options)` and count the call.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        Registry::standard()
            .call(
                "trim_box",
                &arguments(values[..4].to_vec(), vec![("options", values[4].clone())]),
            )
            .map(|output| output.value)
            .map_err(|error| HostFailure::new(error.message))
    }
}

/// A `trim_box` result reports `all_requested_exclusions_removed` with its residual rows, and a host
/// trimmer that returns such a result unchanged runs inside `optimize_box`, whose trim records report
/// the same key with the native recount.
///
/// Regression: the box trim converter omits `all_requested_exclusions_removed` (a native method, which
/// serde does not write), or the host trimmer reader rejects the `trim_box` keys
/// `residual_exclusion_indices` and `all_requested_exclusions_removed`, so a forwarded native result
/// fails the run with "unknown trim result field".
#[test]
fn box_trim_results_report_removed_exclusions_and_reenter_as_trimmer_replies() {
    let registry = Registry::standard();
    // Row 2 is the only requested exclusion, and the trimmed box can leave it out.
    let trimmed = registry
        .call(
            "trim_box",
            &arguments(
                vec![
                    Value::real_array(vec![3, 1], vec![0.2, 0.4, 0.8]).expect("samples"),
                    Value::bool_array(vec![3], vec![true, true, false]).expect("viable"),
                    Value::List(vec![Value::List(vec![Value::UInt(2)])]),
                ],
                vec![],
            ),
        )
        .expect("trim")
        .value;
    assert_exclusion_signal(&trimmed);
    assert!(
        field(&trimmed, "all_requested_exclusions_removed")
            .as_bool()
            .expect("signal")
    );

    let calls = Rc::new(Cell::new(0));
    let options = Value::Record(vec![
        ("number_samples".into(), Value::UInt(8)),
        ("maximum_iterations".into(), Value::UInt(2)),
    ]);
    let result = registry
        .call(
            "optimize_box",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(HalfDeficit)),
                    unit_box(),
                    unit_box(),
                ],
                vec![
                    ("options", options),
                    ("seed", Value::UInt(2)),
                    (
                        "trimmer",
                        Value::Callback(CallbackCell::new(ForwardingTrimmer {
                            calls: Rc::clone(&calls),
                        })),
                    ),
                ],
            ),
        )
        .expect("box run with a forwarding trimmer")
        .value;
    assert!(calls.get() >= 1);
    let trims: Vec<&Value> = field(&result, "iterations")
        .as_list()
        .expect("records")
        .iter()
        .map(|record| field(record, "trimming"))
        .filter(|trim| !matches!(trim, Value::None))
        .collect();
    assert_eq!(trims.len(), calls.get());
    for trim in trims {
        assert_exclusion_signal(trim);
    }
}

/// Component trim results and component iteration records report `all_requested_exclusions_removed`:
/// true or false with the residual rows after a trim, and None in a record without a trim.
///
/// Regression: the component trim converter or the component iteration converter omits the key, because
/// serde does not write the native methods.
#[test]
fn component_trim_records_report_removed_exclusions() {
    let registry = Registry::standard();
    let region = registry
        .call(
            "CandidateRegion.box_region",
            &arguments(vec![unit_box()], vec![]),
        )
        .expect("region")
        .value;
    let layout = Value::Object(
        registry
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
            .object,
    );
    let trimmed = registry
        .call(
            "trim_components",
            &arguments(
                vec![
                    Value::List(vec![region]),
                    layout.clone(),
                    Value::real_array(vec![3, 1], vec![0.2, 0.4, 0.8]).expect("samples"),
                    Value::bool_array(vec![3], vec![true, true, false]).expect("acceptable"),
                    Value::bool_array(vec![3], vec![true, true, true]).expect("useful"),
                    Value::real_array(vec![3], vec![-1.0, -1.0, 1.0]).expect("scores"),
                ],
                vec![("seed", Value::UInt(1))],
            ),
        )
        .expect("component trim")
        .value;
    assert_exclusion_signal(&trimmed);

    let result = registry
        .call(
            "optimize_components_from_box",
            &arguments(
                vec![
                    Value::Callback(CallbackCell::new(HalfDeficit)),
                    unit_box(),
                    unit_box(),
                    layout,
                ],
                vec![
                    (
                        "options",
                        Value::Record(vec![
                            ("number_samples".into(), Value::UInt(8)),
                            ("maximum_iterations".into(), Value::UInt(2)),
                        ]),
                    ),
                    ("seed", Value::UInt(2)),
                ],
            ),
        )
        .expect("component run")
        .value;
    let records = field(&result, "iterations").as_list().expect("records");
    assert!(!records.is_empty());
    for record in records {
        match field(record, "residual_exclusion_indices") {
            Value::None => assert!(matches!(
                field(record, "all_requested_exclusions_removed"),
                Value::None
            )),
            rows => assert_eq!(
                field(record, "all_requested_exclusions_removed")
                    .as_bool()
                    .expect("signal"),
                row_indices(rows).is_empty()
            ),
        }
    }
}

/// `find_convex_hull_facet_normal_inside` takes `face_point_preference`: `vertex` gives the first indexed vertex
/// of each facet, the omitted default gives the facet center, both give the same normals, facets, and measure,
/// and another name is an input error with the exact text.
///
/// Fixture: the unit square, whose four edge facets have exact centers.
/// Regression: the bridge passes the center choice for every call, so C, C++, and Julia callers cannot select
/// the vertex reference point, or an unknown name falls back to a default silently.
#[test]
fn inward_hull_takes_the_face_point_preference() {
    let registry = Registry::standard();
    let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let points =
        Value::real_array(vec![4, 2], corners.iter().flatten().copied().collect()).expect("points");
    let run = |keywords: Vec<(&str, Value)>| {
        registry.call(
            "find_convex_hull_facet_normal_inside",
            &arguments(vec![points.clone()], keywords),
        )
    };
    let center = run(vec![]).expect("center hull").value;
    let vertex = run(vec![(
        "face_point_preference",
        Value::Text("vertex".into()),
    )])
    .expect("vertex hull")
    .value;
    for name in ["inward_normals", "facet_indices", "measure"] {
        assert_eq!(
            format!("{:?}", field(&vertex, name)),
            format!("{:?}", field(&center, name)),
            "{name}"
        );
    }
    let (shape, indices) = field(&vertex, "facet_indices")
        .as_index_array()
        .expect("facets");
    assert_eq!(shape, &[4, 2]);
    let (_, vertex_points) = field(&vertex, "facet_points")
        .as_real_array()
        .expect("vertex references");
    let (_, center_points) = field(&center, "facet_points")
        .as_real_array()
        .expect("center references");
    for facet in 0..shape[0] {
        let first = corners[indices[2 * facet] as usize];
        let second = corners[indices[2 * facet + 1] as usize];
        assert_eq!(&vertex_points[2 * facet..2 * facet + 2], &first);
        let middle = [(first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0];
        assert_eq!(&center_points[2 * facet..2 * facet + 2], &middle);
    }
    let error = run(vec![(
        "face_point_preference",
        Value::Text("corner".into()),
    )])
    .expect_err("unknown reference point");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(
        error.message,
        "face_point_preference must be center or vertex"
    );
}

/// Own a one-dimensional `DesignBox` object `[lower, upper]`.
fn interval(lower: f64, upper: f64) -> Value {
    Value::Object(ObjectCell::new(
        "DesignBox",
        DesignBox::new(Array1::from_vec(vec![lower]), Array1::from_vec(vec![upper]))
            .expect("interval"),
    ))
}

/// Build the linear-row record `{matrix, rhs}` of `matrix * x <= rhs` or `matrix * x = rhs`.
fn linear_rows(rows: usize, columns: usize, matrix: Vec<f64>, rhs: Vec<f64>) -> Value {
    Value::Record(vec![
        (
            "matrix".into(),
            Value::real_array(vec![rows, columns], matrix).expect("matrix"),
        ),
        (
            "rhs".into(),
            Value::real_array(vec![rhs.len()], rhs).expect("rhs"),
        ),
    ])
}

/// The hard linear rows of the common-design options reach the native search: an inequality row qualifies
/// the known designs, an equality row gives the linear-program witness, and a record without `rhs` and rows of
/// another width are input errors.
///
/// Fixture: cases L1 and L6 of the G342 reference vector: box regions `[0, 2]` and `[1, 3]` in the domain
/// `[0, 4]` (common bounds `[1, 2]`), tolerance `1e-6`, no score search. L1: known designs 1.5, 1.2, 2.5 and
/// the row `x <= 1.3` select 1.2 (`existing-design`, one pooled member row). L6: the row `x = 1.2` and the
/// linear program give 1.2 (`linear-program`).
/// Regression: the bridge rejects `linear_inequalities` or `linear_equalities` as unknown common-design
/// options, so C, C++, and Julia callers cannot constrain the witness with linear rows.
#[test]
fn common_design_linear_rows_decide_the_witness() {
    let registry = Registry::standard();
    let regions = Value::List(
        [(0.0, 2.0), (1.0, 3.0)]
            .into_iter()
            .map(|(lower, upper)| {
                registry
                    .call(
                        "CandidateRegion.box_region",
                        &arguments(vec![interval(0.0, 4.0), interval(lower, upper)], vec![]),
                    )
                    .expect("box region")
                    .value
            })
            .collect(),
    );
    let search = |known: &[f64], extra: Vec<(&str, Value)>, linear_program: bool| {
        let mut options = vec![
            (
                "known_designs".to_string(),
                Value::List(
                    known
                        .iter()
                        .map(|&value| Value::real_array(vec![1], vec![value]).expect("design"))
                        .collect(),
                ),
            ),
            ("check_existing_samples".into(), Value::Bool(false)),
            ("check_score_optimization".into(), Value::Bool(false)),
            (
                "check_with_linear_program".into(),
                Value::Bool(linear_program),
            ),
            ("feasibility_tolerance".into(), Value::Real(1e-6)),
        ];
        options.extend(
            extra
                .into_iter()
                .map(|(key, value)| (key.to_string(), value)),
        );
        registry
            .call(
                "find_common_design",
                &arguments(
                    vec![regions.clone()],
                    vec![("options", Value::Record(options))],
                ),
            )
            .map(|output| output.value)
    };
    let design = |result: &Value| field(result, "design").as_real_array().expect("design").1[0];

    let known = search(
        &[1.5, 1.2, 2.5],
        vec![(
            "linear_inequalities",
            linear_rows(1, 1, vec![1.0], vec![1.3]),
        )],
        false,
    )
    .expect("L1");
    assert_eq!(
        field(&known, "outcome").as_text().expect("outcome"),
        "feasible"
    );
    assert_eq!(
        field(&known, "reason").as_text().expect("reason"),
        "existing-design"
    );
    assert_eq!(design(&known), 1.2);
    assert_eq!(
        field(field(&known, "diagnostics"), "pooled_member_rows")
            .as_uint()
            .expect("count"),
        1
    );

    let program = search(
        &[],
        vec![("linear_equalities", linear_rows(1, 1, vec![1.0], vec![1.2]))],
        true,
    )
    .expect("L6");
    assert_eq!(
        field(&program, "outcome").as_text().expect("outcome"),
        "feasible"
    );
    assert_eq!(
        field(&program, "reason").as_text().expect("reason"),
        "linear-program"
    );
    assert!(
        (design(&program) - 1.2).abs() <= 1e-9,
        "{}",
        design(&program)
    );

    let missing = Value::Record(vec![(
        "matrix".into(),
        Value::real_array(vec![1, 1], vec![1.0]).expect("matrix"),
    )]);
    let error =
        search(&[], vec![("linear_inequalities", missing)], false).expect_err("rows without rhs");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(error.message, "linear_inequalities needs rhs");
    let error = search(
        &[],
        vec![(
            "linear_equalities",
            linear_rows(1, 2, vec![1.0, 1.0], vec![1.2]),
        )],
        false,
    )
    .expect_err("rows of another width");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(
        error
            .message
            .ends_with("linear rows need one column per design coordinate"),
        "{}",
        error.message
    );
}

/// Family cost of a packed design: the sum of its coordinates. The counter observes each call.
struct DesignSum {
    calls: Rc<Cell<usize>>,
}
impl HostCallback for DesignSum {
    /// Read the design vector that precedes the `AssignmentScheme` object and return its sum.
    fn call(&self, args: Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        let values = args
            .as_list()
            .map_err(|error| HostFailure::new(error.message))?;
        let (_, design) = values[0]
            .as_real_array()
            .map_err(|error| HostFailure::new(error.message))?;
        Ok(Value::Real(design.iter().sum()))
    }
}

/// The prepared linear rows of a family assignment constrain its cost search and its verification; prepared
/// rows of another packed width and linear rows in the common-design options are input errors before any cost.
///
/// Fixture: the box case of the G349 reference vector: two variant boxes `[0, 1]`, the cost `sum(design)`, the
/// row `x >= 0.8` for the assignment `(0, 0)`, and the default sequential quadratic programming. The generated
/// start 0.5 violates the row, so the incumbent check rejects it (`linear-inequality`, residual 0.3), and the
/// proposal gives the cost 0.8.
/// Regression: the bridge rejects `linear_inequalities` as an unknown prepared family field, or C, C++, and
/// Julia callers lose the linear rejection reason and residuals of the check records.
#[test]
fn prepared_family_linear_rows_constrain_the_assignment_cost() {
    let registry = Registry::standard();
    let calls = Rc::new(Cell::new(0));
    let family = |groups: Vec<u64>, rows: Value, options: Vec<(String, Value)>| {
        let assignment = Value::index_array(vec![groups.len()], groups).expect("labels");
        registry
            .call(
                "optimize_product_family",
                &arguments(
                    vec![Value::Callback(CallbackCell::new(DesignSum {
                        calls: Rc::clone(&calls),
                    }))],
                    vec![
                        (
                            "boxes",
                            Value::List(vec![interval(0.0, 1.0), interval(0.0, 1.0)]),
                        ),
                        (
                            "prepared_assignments",
                            Value::List(vec![Value::Record(vec![
                                ("assignment".into(), assignment),
                                ("linear_inequalities".into(), rows),
                            ])]),
                        ),
                        ("options", Value::Record(options)),
                        ("seed", Value::UInt(1)),
                    ],
                ),
            )
            .map(|output| output.value)
    };
    let retain = vec![("retain_candidates".to_string(), Value::Bool(true))];
    let result = family(
        vec![0, 0],
        linear_rows(1, 1, vec![-1.0], vec![-0.8]),
        retain.clone(),
    )
    .expect("family search with prepared rows");
    let candidates = field(&result, "candidates").as_list().expect("candidates");
    let shared = candidates
        .iter()
        .find(|candidate| {
            field(candidate, "assignment")
                .as_object()
                .and_then(|object| {
                    object.with::<designopt_sso::family::AssignmentScheme, _>(|assignment| {
                        Ok(assignment.groups() == [0, 0])
                    })
                })
                .expect("assignment object")
        })
        .expect("candidate (0, 0)");
    let cost = field(shared, "cost").as_real().expect("cost");
    assert!((cost - 0.8).abs() <= 1e-6, "{cost}");
    let evidence = field(shared, "evidence");
    assert_eq!(
        field(evidence, "source").as_text().expect("source"),
        "candidate"
    );
    let incumbent = field(evidence, "incumbent");
    assert_eq!(
        field(incumbent, "rejection_reason")
            .as_text()
            .expect("reason"),
        "linear-inequality"
    );
    // A native `Vec<f64>` residual field becomes a list of reals.
    let residual = field(incumbent, "linear_inequality")
        .as_list()
        .expect("linear residuals");
    assert_eq!(residual.len(), 1);
    let residual = residual[0].as_real().expect("residual");
    assert!((residual - 0.3).abs() <= 1e-12, "{residual}");

    calls.set(0);
    let error = family(
        vec![0, 1],
        linear_rows(1, 1, vec![1.0], vec![0.5]),
        retain.clone(),
    )
    .expect_err("one column for a packed width of two");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(
        error.message.ends_with(
            "prepared assignment linear rows need finite coefficients, one right-hand side per row, and one column per packed design coordinate"
        ),
        "{}",
        error.message
    );
    let mut common = retain;
    common.push((
        "common_design".into(),
        Value::Record(vec![(
            "linear_inequalities".into(),
            linear_rows(1, 1, vec![1.0], vec![0.5]),
        )]),
    ));
    let error = family(vec![0, 0], Value::None, common).expect_err("common-design rows");
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert!(
        error.message.ends_with(
            "set linear rows per assignment in PreparedFamilyAssignment; the common-design search of a family takes none"
        ),
        "{}",
        error.message
    );
    assert_eq!(calls.get(), 0);
}
