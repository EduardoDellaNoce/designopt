//! Protect error-evidence sanitization, stale scope tokens, and conservative panic poisoning.
use super::*;
use designopt_bridge::{
    Args, BridgeError, CallContext, Class, ERROR_DETAILS_SCHEMA, ErrorKind, Method, ObjectRef,
    PlainValue, Registry,
};

/// A stale scope token stays rejected after many later handle allocations.
#[test]
fn stale_scope_token_is_rejected_after_later_allocations() {
    let _fixture = Fixture::new();
    let (value, _, _, scope_token) = callback(3);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    callback
        .call(
            Value::List(Vec::new()),
            &mut CallScope::new(FailureLatch::new(), None),
        )
        .unwrap();
    let fresh: Vec<ValueHandle> = (0..64).map(|_| ValueHandle::native(Value::None)).collect();
    let arg = ValueHandle::native(Value::None);
    let mut output = ptr::null_mut();
    // SAFETY: The stale token is checked by the handle store before any native access.
    // arg is live and output is a writable local slot.
    let code = unsafe {
        dopt_scope_request(
            scope_token.load(Ordering::Relaxed) as *mut DoptScope,
            b"probe".as_ptr().cast(),
            5,
            arg.0,
            &mut output,
            ptr::null_mut(),
        )
    };
    assert_eq!(code, status::ABI_MISUSE);
    assert!(output.is_null());
    drop(fresh);
}

/// An adapter fault with an inconsistent evidence array publishes sanitized evidence that the getter returns.
#[test]
fn error_details_never_publish_inconsistent_arrays() {
    let _fixture = Fixture::new();
    let malformed = BridgeError {
        kind: ErrorKind::Evaluation,
        message: "malformed evidence".into(),
        details: Some(Box::new(PlainValue::Record(vec![
            (
                "schema".into(),
                PlainValue::Text(ERROR_DETAILS_SCHEMA.into()),
            ),
            (
                "sample".into(),
                PlainValue::RealArray {
                    shape: vec![1 << 20],
                    data: vec![1.0],
                },
            ),
        ]))),
    };
    let mut raw_error = ptr::null_mut();
    // SAFETY: raw_error is a writable local output slot.
    let _ = unsafe { boundary(&mut raw_error, || Err(adapter::fault(malformed))) };
    let error = ErrorHandle(raw_error);
    let mut details = ptr::null_mut();
    // SAFETY: error is live on this thread; details is a writable local slot.
    let code = unsafe { dopt_error_details(error.0, &mut details, ptr::null_mut()) };
    let details = ValueHandle(details);
    // The adapter path publishes sanitized evidence, so the getter succeeds.
    assert_eq!(code, status::OK);
    assert!(
        Value::clone(&copy_value(details.0).unwrap())
            .validate()
            .is_ok(),
        "published evidence violates the array contract"
    );
}

struct MalformedEvidenceService;
impl ScopeServices for MalformedEvidenceService {
    /// Return a callback failure whose directly constructed evidence has no schema.
    fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
        Err(BridgeError {
            kind: ErrorKind::CallbackFailed,
            message: "nested failure".into(),
            details: Some(Box::new(PlainValue::Record(Vec::new()))),
        })
    }
}

/// A malformed evidence record cannot turn a callback failure into an input error.
#[test]
fn malformed_scope_evidence_keeps_the_callback_failure_status() {
    let _fixture = Fixture::new();
    let (value, _, _, _) = callback(2);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let mut service = MalformedEvidenceService;
    let latch = FailureLatch::new();
    let error = callback
        .call(
            Value::List(Vec::new()),
            &mut CallScope::new(latch.clone(), Some(&mut service)),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(latch.check().unwrap_err().kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "nested failure");
    let details = Value::from(*error.details.expect("checked replacement evidence"));
    assert_validation_evidence(&details);
}

/// Check the public replacement evidence: valid, schema-tagged, with a reason, and without the bad sample.
fn assert_validation_evidence(value: &Value) {
    value
        .validate()
        .expect("sanitized evidence must satisfy every shape and record invariant");
    assert!(
        matches!(value.field("schema").unwrap(), Some(Value::Text(schema)) if schema == ERROR_DETAILS_SCHEMA)
    );
    assert!(
        matches!(value.field("details_validation_error").unwrap(), Some(Value::Text(message)) if !message.is_empty())
    );
    assert!(value.field("sample").unwrap().is_none());
}

/// Build deliberately inconsistent native evidence without using the checked attachment API.
fn malformed_array_details() -> Option<Box<PlainValue>> {
    Some(Box::new(PlainValue::Record(vec![
        (
            "schema".into(),
            PlainValue::Text(ERROR_DETAILS_SCHEMA.into()),
        ),
        (
            "sample".into(),
            PlainValue::RealArray {
                shape: vec![1 << 20],
                data: vec![1.0],
            },
        ),
    ])))
}

/// All C error publication paths sanitize evidence while retaining the original category and message.
#[test]
fn raw_fault_publication_retains_category_and_replaces_malformed_evidence() {
    let _fixture = Fixture::new();
    let mut raw_error = ptr::null_mut();
    // SAFETY: raw_error is a writable local slot. PlainValue holds no host/native handles.
    let code = unsafe {
        boundary(&mut raw_error, || {
            Err(Fault {
                kind: status::EVALUATION_ERROR,
                message: "original native evaluation failure".into(),
                details: malformed_array_details(),
            })
        })
    };
    let error = ErrorHandle(raw_error);
    assert_eq!(code, status::EVALUATION_ERROR);
    let mut text = ptr::null();
    let mut length = 0;
    assert_eq!(
        // SAFETY: error owns a live error on this thread. text and length are
        // distinct writable stack slots; the message stays borrowed from error.
        unsafe { dopt_error_message(error.0, &mut text, &mut length) },
        status::OK
    );
    assert_eq!(
        // SAFETY: error_message returned length readable UTF-8 bytes. error
        // remains live and unchanged through this synchronous borrowed-slice read.
        unsafe { pointers::read_slice(text.cast::<u8>(), length) }.unwrap(),
        b"original native evaluation failure"
    );
    let mut details = ptr::null_mut();
    assert_eq!(
        // SAFETY: error owns the live source token on this thread. details is
        // a distinct writable stack output; it receives a separately owned clone.
        unsafe { dopt_error_details(error.0, &mut details, ptr::null_mut()) },
        status::OK
    );
    let details = ValueHandle(details);
    assert_validation_evidence(&Value::clone(&copy_value(details.0).unwrap()));
}

/// The details getter revalidates even an error that bypassed normal publication.
#[test]
fn details_getter_replaces_unchecked_stored_payload_before_exposing_values() {
    let _fixture = Fixture::new();
    let mut raw_error = ptr::null_mut();
    // SAFETY: raw_error is a writable local output. This fixture bypasses the
    // normal publication guard to protect the getter's own validation contract.
    unsafe {
        Pending::new(
            Kind::Error,
            Fault {
                kind: status::CALLBACK_FAILED,
                message: "first original callback failure".into(),
                details: malformed_array_details(),
            },
        )
        .unwrap()
        .publish(&mut raw_error)
    }
    .unwrap();
    let error = ErrorHandle(raw_error);
    let mut details = ptr::null_mut();
    assert_eq!(
        // SAFETY: error stays owned and live on this thread. details is a
        // writable stack slot; the getter validates evidence before publishing its clone.
        unsafe { dopt_error_details(error.0, &mut details, ptr::null_mut()) },
        status::OK
    );
    let details = ValueHandle(details);
    assert_validation_evidence(&Value::clone(&copy_value(details.0).unwrap()));
    // SAFETY: error remains a live owner-thread token.
    assert_eq!(unsafe { dopt_error_kind(error.0) }, status::CALLBACK_FAILED);
}

struct PoisonReplyService;
impl ScopeServices for PoisonReplyService {
    /// Return an existing poison signal, without raising a new Rust panic.
    fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
        Err(BridgeError::new(
            ErrorKind::Panic,
            "existing native poison signal",
        ))
    }
}

/// Keep an outer object borrow active while the callback receives a Panic status.
fn propagate_poison_reply(
    object: &ObjectRef,
    _args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    object.with_mut::<designopt_bridge::CallbackRef, _>(|callback| {
        let mut service = PoisonReplyService;
        let mut scope = context.callback_scope(Some(&mut service));
        callback.call(Value::List(Vec::new()), &mut scope)
    })
}

/// A Panic reply conservatively poisons the outer object but is not a new CAPI catch.
#[test]
fn native_panic_status_poisons_outer_object_without_incrementing_caught_panics() {
    let _fixture = Fixture::new();
    let (value, _, _, _) = callback(2);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let object = ObjectCell::new("PoisonReplyObject", callback);
    const METHODS: &[Method] = &[Method {
        name: "probe",
        doc: "Propagate an existing native poison signal.",
        params: &[],
        run: propagate_poison_reply,
    }];
    let mut registry = Registry::new();
    registry
        .register_class(Class {
            name: "PoisonReplyObject",
            doc: "Poison propagation fixture.",
            constructor: None,
            methods: METHODS,
            getters: &[],
        })
        .unwrap();
    let before = status::PANICS.load(Ordering::Relaxed);
    let error = registry
        .call_method(&object, "probe", &Value::Record(Vec::new()))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Panic);
    assert_eq!(error.message, "existing native poison signal");
    assert_eq!(
        object
            .with::<designopt_bridge::CallbackRef, _>(|_| Ok(()))
            .unwrap_err()
            .kind,
        ErrorKind::Panic
    );
    assert_eq!(status::PANICS.load(Ordering::Relaxed), before);
}
