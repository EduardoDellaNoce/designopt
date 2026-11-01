//! Literal, unrun regressions for revision 3 error evidence and panic propagation.

use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallScope, CallbackCell, Class, ErrorKind,
    FailureLatch, Getter, HostCallback, HostFailure, Method, ObjectCell, ObjectRef, Operation,
    PlainValue, Registry, ScopeServices, Value,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Build schema-qualified details with one named field, without JSON transport.
fn details(name: &str, value: PlainValue) -> PlainValue {
    PlainValue::Record(vec![
        (
            "schema".into(),
            PlainValue::Text("designopt.error-details/1".into()),
        ),
        (name.into(), value),
    ])
}

/// Inspect a named details field without converting its numerical data.
fn field<'a>(record: &'a PlainValue, name: &str) -> &'a PlainValue {
    let PlainValue::Record(entries) = record else {
        panic!("expected details record")
    };
    &entries
        .iter()
        .find(|(key, _)| key == name)
        .expect("expected details field")
        .1
}

/// Keep the original host failure when a later panic payload also panics during destruction.
#[test]
fn latched_host_failure_survives_panicking_payload_destruction() -> BridgeResult<()> {
    struct PanickingPayload;
    impl Drop for PanickingPayload {
        /// Exercise the review's hostile destructor scenario without global state.
        fn drop(&mut self) {
            panic!("secondary payload panic");
        }
    }
    /// Latch the original host failure, then raise a panic with a hostile payload.
    fn failed_handler(_args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
        context
            .failure_latch
            .capture(HostFailure::new("first original host failure"));
        std::panic::panic_any(PanickingPayload)
    }
    let mut registry = Registry::new();
    registry.register_operation(Operation {
        name: "host_then_panic",
        family: "test",
        doc: "Protect review finding L3.",
        params: &[],
        run: failed_handler,
    })?;
    let caught = catch_unwind(AssertUnwindSafe(|| {
        registry.call("host_then_panic", &Value::Record(vec![]))
    }));
    assert!(
        caught.is_ok(),
        "panic-payload destruction escaped registry isolation"
    );
    let error = caught.expect("registry must not unwind").unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "first original host failure");
    Ok(())
}

/// Reject malformed evidence and merge host and native evidence without changing the first host identity.
#[test]
fn checked_details_keep_first_fields_and_partial_native_work() -> BridgeResult<()> {
    /// Return partial native work after recording provider-side evidence on the host failure.
    fn partial_failure(_args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
        context.failure_latch.capture(
            HostFailure::new("original provider exception")
                .with_details(details("provider", PlainValue::Text("first".into())))?,
        );
        context
            .failure_latch
            .annotate_details(details("unavailable", PlainValue::None))?;
        let native = PlainValue::Record(vec![
            (
                "schema".into(),
                PlainValue::Text("designopt.error-details/1".into()),
            ),
            (
                "provider".into(),
                PlainValue::Text("later must not replace first".into()),
            ),
            (
                "partial_evaluation".into(),
                PlainValue::RealArray {
                    shape: vec![2],
                    data: vec![-0.0, f64::from_bits(0x7ff8_0000_0000_1234)],
                },
            ),
        ]);
        Err(
            BridgeError::new(ErrorKind::Evaluation, "native evaluation stopped")
                .with_details(native)?,
        )
    }
    for invalid in [
        PlainValue::None,
        PlainValue::Record(vec![]),
        PlainValue::Record(vec![("schema".into(), PlainValue::Text(String::new()))]),
        details(
            "bad_array",
            PlainValue::RealArray {
                shape: vec![2],
                data: vec![1.0],
            },
        ),
    ] {
        assert!(BridgeError::invalid("error").with_details(invalid).is_err());
    }
    let latch = FailureLatch::new();
    assert!(
        latch
            .annotate_details(details("before_failure", PlainValue::None))
            .is_err()
    );
    latch.capture(HostFailure::new("first"));
    latch.annotate_details(details("kept", PlainValue::Text("original".into())))?;
    assert!(latch.annotate_details(PlainValue::Record(vec![])).is_err());
    assert_eq!(
        field(
            latch
                .first()
                .expect("first failure")
                .details
                .as_deref()
                .expect("original details"),
            "kept"
        ),
        &PlainValue::Text("original".into())
    );
    let left = BridgeError::invalid("same").with_details(details("value", PlainValue::Int(1)))?;
    let right = BridgeError::invalid("same").with_details(details("value", PlainValue::Int(2)))?;
    assert_ne!(left, right, "error equality must include evidence");
    let mut registry = Registry::new();
    registry.register_operation(Operation {
        name: "partial_failure",
        family: "test",
        doc: "Preserve typed provider and partial native evidence.",
        params: &[],
        run: partial_failure,
    })?;
    let error = registry
        .call("partial_failure", &Value::Record(vec![]))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "original provider exception");
    let evidence = error.details.as_deref().expect("typed merged details");
    assert_eq!(
        field(evidence, "provider"),
        &PlainValue::Text("first".into())
    );
    assert!(matches!(field(evidence, "unavailable"), PlainValue::None));
    let PlainValue::RealArray { shape, data } = field(evidence, "partial_evaluation") else {
        panic!("expected plain partial array")
    };
    assert_eq!(shape, &[2]);
    assert_eq!(data[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(data[1].to_bits(), 0x7ff8_0000_0000_1234);
    let _send_sync_error: Box<dyn std::error::Error + Send + Sync> = Box::new(error);
    Ok(())
}

struct PanickingProbe {
    latch: FailureLatch,
    record_earlier_host_failure: bool,
}
impl ScopeServices for PanickingProbe {
    /// Panic during a native request, before the host handles its translated status.
    fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
        if self.record_earlier_host_failure {
            self.latch
                .capture(HostFailure::new("earlier host exception"));
        }
        panic!("nested native probe panic")
    }
}

struct SwallowingHost;
impl HostCallback for SwallowingHost {
    /// Model C API panic capture and a host that ignores the resulting inner failure.
    fn call(&self, _args: &Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let caught = catch_unwind(AssertUnwindSafe(|| scope.request("probe", &Value::None)));
        let host_result = Ok(Value::None);
        if let Err(payload) = caught {
            // The C API adapter retains this payload while the foreign host ignores its status.
            // It resumes only after foreign return, scope-frame expiry, and result cleanup.
            drop(host_result);
            std::panic::resume_unwind(payload);
        }
        host_result
    }
    /// Keep this fixture on its owner thread.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// Poison an object after a swallowed inner native panic, while preserving any earlier host exception.
#[test]
fn swallowed_native_probe_panic_still_poisons_the_owning_object() -> BridgeResult<()> {
    /// Hold the native object lock while calling the host and its native probe.
    fn call_probe(
        object: &ObjectRef,
        _args: &Args,
        context: &mut CallContext,
    ) -> BridgeResult<Value> {
        object.with_mut::<bool, _>(|earlier| {
            let host = CallbackCell::new(SwallowingHost);
            let mut service = PanickingProbe {
                latch: context.failure_latch.clone(),
                record_earlier_host_failure: *earlier,
            };
            let mut scope = context.callback_scope(Some(&mut service));
            host.call(&Value::List(vec![]), &mut scope)
        })
    }
    /// Read the native state only when its mutex remains usable.
    fn state(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
        object.with::<bool, _>(|value| Ok(Value::Bool(*value)))
    }
    let mut registry = Registry::new();
    registry.register_class(Class {
        name: "ProbeObject",
        doc: "Test a swallowed native panic while native state is locked.",
        constructor: None,
        methods: &[Method {
            name: "probe",
            doc: "Call the nested native probe.",
            params: &[],
            run: call_probe,
        }],
        getters: &[Getter {
            name: "state",
            doc: "Read the native state.",
            get: state,
        }],
    })?;
    for earlier in [false, true] {
        let object = ObjectCell::new("ProbeObject", earlier);
        let error = registry
            .call_method(&object, "probe", &Value::Record(vec![]))
            .unwrap_err();
        assert_eq!(
            error.kind,
            if earlier {
                ErrorKind::CallbackFailed
            } else {
                ErrorKind::Panic
            }
        );
        assert_eq!(
            error.message,
            if earlier {
                "earlier host exception"
            } else {
                "nested native probe panic"
            }
        );
        assert_eq!(
            registry
                .call_method(&object, "state", &Value::Record(vec![]))
                .unwrap_err()
                .kind,
            ErrorKind::Panic
        );
    }
    Ok(())
}
