//! Unrun round 2 regressions pinned to the root's Q1 Option A decision.

use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallScope, CallbackCell, ErrorKind, FailureLatch,
    HostCallback, HostFailure, Operation, PlainValue, Registry, ScopeServices, Value,
};

/// Borrow one named plain field without numerical conversion.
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

struct MalformedEvidenceService;
impl ScopeServices for MalformedEvidenceService {
    /// Return a public-field error with an invalid array inside its evidence record.
    fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
        Err(BridgeError {
            kind: ErrorKind::CallbackFailed,
            message: "nested failure".into(),
            details: Some(Box::new(PlainValue::Record(vec![
                (
                    "schema".into(),
                    PlainValue::Text("designopt.error-details/1".into()),
                ),
                (
                    "sample".into(),
                    PlainValue::RealArray {
                        shape: vec![1 << 20],
                        data: vec![1.0],
                    },
                ),
            ]))),
        })
    }
}

struct ScopeFailureHost;
impl HostCallback for ScopeFailureHost {
    /// Forward a scope failure through public HostFailure fields, as a foreign adapter can do.
    fn call(&self, _args: &Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        scope
            .request("probe", &Value::None)
            .map_err(|error| HostFailure {
                message: error.message,
                details: error.details,
            })
    }
    /// Keep this fixture on its owner thread.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// R2-T3: malformed scope evidence cannot replace the callback category or first message.
#[test]
fn malformed_scope_evidence_keeps_the_callback_failure_status() -> BridgeResult<()> {
    let callback = CallbackCell::new(ScopeFailureHost);
    let mut service = MalformedEvidenceService;
    let latch = FailureLatch::new();
    let error = callback
        .call(
            &Value::List(vec![]),
            &mut CallScope::new(latch.clone(), Some(&mut service)),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "nested failure");
    error.validate_details()?;
    assert!(
        matches!(field(error.details.as_deref().expect("sanitized evidence"), "details_validation_error"), PlainValue::Text(message) if !message.is_empty())
    );
    assert_eq!(latch.check().unwrap_err().kind, ErrorKind::CallbackFailed);

    let manual = BridgeError {
        kind: ErrorKind::Evaluation,
        message: "manual native error".into(),
        details: Some(Box::new(PlainValue::Record(vec![]))),
    }
    .into_checked();
    assert_eq!(manual.kind, ErrorKind::Evaluation);
    assert_eq!(manual.message, "manual native error");
    manual.validate_details()?;
    let manual_host = HostFailure {
        message: "first host".into(),
        details: Some(Box::new(PlainValue::Record(vec![]))),
    };
    let first = FailureLatch::new();
    first.capture(manual_host);
    let checked = first.check().unwrap_err();
    assert_eq!(checked.kind, ErrorKind::CallbackFailed);
    assert_eq!(checked.message, "first host");
    checked.validate_details()?;
    Ok(())
}

/// R2-T4: keep the first host failure and make a later free-operation panic observable.
#[test]
fn later_native_panic_after_host_failure_remains_observable() -> BridgeResult<()> {
    /// Latch a host failure, then panic with a text payload.
    fn host_then_text_panic(_args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
        context
            .failure_latch
            .capture(HostFailure::new("first original host failure"));
        panic!("later native panic")
    }
    let mut registry = Registry::new();
    registry.register_operation(Operation {
        name: "host_then_text_panic",
        family: "test",
        doc: "Keep a later panic observable.",
        params: &[],
        run: host_then_text_panic,
    })?;
    let error = registry
        .call("host_then_text_panic", &Value::Record(vec![]))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "first original host failure");
    error.validate_details()?;
    let evidence = error.details.as_deref().expect("secondary panic evidence");
    assert_eq!(
        field(field(evidence, "native_panic"), "message"),
        &PlainValue::Text("later native panic".into())
    );
    Ok(())
}
